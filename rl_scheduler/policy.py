"""Transferable REINFORCE policy (M4) on the shared scheduling moves.

The policy sees a fixed-size vector of *local* features for the group being
decided and the next group, plus hardware scalars. It never sees the graph
size directly, so one network works on graphs of any size. It outputs one
logit per shared move (0 = KEEP, 1..5 = RETILE, 6..10 = FUSE); moves that fail
the cheap structural checks are masked out.

Every scored move goes through the shared counter. A move the evaluator
rejects falls back to KEEP, so the schedule is always valid.
"""
import math

import torch
from torch import nn
from torch.distributions import Categorical

from scheduling import (FUSE, KEEP, TILE_SCALES, Action, apply, decode, encode, initial_state,
                        legal_actions, num_actions, tile_for)
from scheduling.actions import _boundary_outputs, _fusable

INVALID_PENALTY = 0.0   # step reward penalty for a scored move the evaluator rejects (0: trying is not punished)


def _log2(x):
    return math.log2(max(x, 1e-12))


def group_features(problem, schedule, index, latencies):
    """9 numbers describing one group; all zeros if the group doesn't exist."""
    groups = schedule["subgraphs"]
    if index >= len(groups):
        return [0.0] * 9
    group = groups[index]
    native = problem["native_granularity"][0]
    capacity = problem["fast_memory_capacity"]
    outputs, _ = _boundary_outputs(problem, group)
    out = next(iter(outputs))
    width, height = problem["widths"][out], problem["heights"][out]
    inner = [problem["widths"][problem["inputs"][op][0]]
             for op in group if problem["op_types"][op] == "MatMul"]
    w, h, k = schedule["granularities"][index]
    mean_latency = sum(latencies) / len(latencies)
    return [
        1.0,                                                   # exists
        _log2(len(group)) / 4,                                 # group size
        len(inner) / len(group),                               # MatMul share
        _log2(width / native) / 4,                             # output width
        _log2(height / native) / 4,                            # output height
        _log2(max(inner, default=native) / native) / 4,        # largest inner size K
        _log2(width * height / capacity) / 4,                  # output vs fast memory
        (w * h * k) ** (1 / 3) / native,                       # current tile size
        _log2(latencies[index] / mean_latency) / 4,            # how slow this group is
    ]


def features(problem, state, latencies):
    native = problem["native_granularity"][0]
    i = state.position
    groups = len(state.schedule["subgraphs"])
    hardware = [_log2(problem["fast_memory_capacity"] / native ** 2) / 4,
                math.log10(problem["slow_memory_bandwidth"]) / 4]
    progress = [i / groups]
    return (group_features(problem, state.schedule, i, latencies)
            + group_features(problem, state.schedule, i + 1, latencies)
            + hardware + progress)


NUM_FEATURES = 9 + 9 + 2 + 1


def working_set(problem, group, tile):
    """Cheap estimate of a group's fast-memory need for one tile (no evaluator call).

    Extends the evaluator's singleton-baseline formula to a group: each boundary
    input contributes one slice (MatMul left input h*k, right input k*w,
    otherwise w*h) and each boundary output w*h.
    """
    w, h, k = tile
    outputs, _ = _boundary_outputs(problem, group)
    produced = {t for op in group for t in problem["outputs"][op]}
    size = {}
    for op in group:
        matmul = problem["op_types"][op] == "MatMul"
        for position, t in enumerate(problem["inputs"][op]):
            if t in produced:
                continue
            piece = (h * k if position == 0 else k * w) if matmul else w * h
            size[t] = max(size.get(t, 0), piece)
    return sum(size.values()) + len(outputs) * w * h


def merge_features(problem, state):
    """12 'what if' numbers: can the next group be merged, and how much memory each tile would need.

    Five catalog tiles for the current group alone, then five for the merged
    group (zeros if the merge is structurally impossible). Each is
    log2(estimated working set / fast memory) / 4, so > 0 means "won't fit".
    """
    capacity = problem["fast_memory_capacity"]
    groups = state.schedule["subgraphs"]
    i = state.position
    alone = groups[i]
    out = [_log2(working_set(problem, alone, tile_for(problem, alone, t)) / capacity) / 4
           for t in range(len(TILE_SCALES))]
    if _fusable(problem, state.schedule, i):
        merged = groups[i] + groups[i + 1]
        out += [1.0, _log2(len(merged)) / 4]
        out += [_log2(working_set(problem, merged, tile_for(problem, merged, t)) / capacity) / 4
                for t in range(len(TILE_SCALES))]
    else:
        out += [0.0, 0.0] + [0.0] * len(TILE_SCALES)
    return out


NUM_MERGE_FEATURES = 2 + 2 * len(TILE_SCALES)


class Policy(nn.Module):
    """Move scores (actor) plus a value estimate (critic) used only in training."""

    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NUM_FEATURES, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, num_actions()))
        self.critic = nn.Sequential(nn.Linear(NUM_FEATURES, hidden), nn.Tanh(),
                                    nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x)

    def prepare(self, problem):
        """Per-graph setup before an episode (nothing for the local MLP)."""

    def inputs(self, problem, state, latencies):
        return torch.tensor(features(problem, state, latencies), dtype=torch.float32)

    def value(self, x):
        return self.critic(x).squeeze(-1)


class MergePolicy(Policy):
    """M4 + 'what if I merge' features (33 inputs); trained/used with retry on rejection."""

    def __init__(self, hidden=64):
        nn.Module.__init__(self)
        n = NUM_FEATURES + NUM_MERGE_FEATURES
        self.net = nn.Sequential(nn.Linear(n, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, num_actions()))
        self.critic = nn.Sequential(nn.Linear(n, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def inputs(self, problem, state, latencies):
        return torch.tensor(features(problem, state, latencies) + merge_features(problem, state),
                            dtype=torch.float32)


def mask_for(problem, state):
    mask = torch.zeros(num_actions(), dtype=torch.bool)
    for action in legal_actions(problem, state):
        mask[encode(action)] = True
    return mask


def run_episode(problem, counter, policy, *, sample, topk=None, allowed=None, retries=None, safe=False):
    """Build one schedule. Returns a dict with state, latency and training traces.

    sample=True samples moves (training). sample=False is frozen inference:
    with topk=None it takes the most likely move; with topk=k it scores the k
    most likely non-KEEP moves and keeps the best one only if it does not make
    the schedule slower (k calls per position at most). `allowed` restricts
    move kinds, e.g. {"keep", "fuse"} for the action-space ablation.
    `retries` (default: policy.retries, else 0): after a rejected move, block
    it and choose again at the same position, up to this many times.
    `safe=True` (inference rule): a scored move that makes the schedule slower
    is treated like a rejected one, so the result is never slower than the
    baseline. It costs no extra calls, since every move is scored anyway.
    """
    if retries is None:
        retries = getattr(policy, "retries", 0)
    state = initial_state(counter.evaluator)
    policy.prepare(problem)
    result = counter.score(state.schedule)          # baseline: free
    latency = result["total_latency"]
    latencies = result["subgraph_latencies"]
    log_probs, entropies, values, rewards, steps = [], [], [], [], []
    blocked, retried = set(), 0
    while not state.done and not counter.exhausted:
        x = policy.inputs(problem, state, latencies)
        mask = mask_for(problem, state)
        for index in blocked:
            mask[index] = False
        if allowed is not None:
            for index in range(num_actions()):
                if decode(index).kind not in allowed:
                    mask[index] = False
            mask[0] = True
        logits = policy(x).masked_fill(~mask, -torch.inf)
        if topk is not None:
            ranked = [int(i) for i in logits.argsort(descending=True) if mask[i] and int(i) != 0]
            best = (latency, apply(problem, state, Action(KEEP)), None)
            for index in ranked[:topk]:
                nxt = apply(problem, state, decode(index))
                scored = counter.score(nxt.schedule)
                if scored["valid"] and scored["total_latency"] <= best[0]:
                    best = (scored["total_latency"], nxt, scored["subgraph_latencies"])
            latency, state = best[0], best[1]
            latencies = best[2] or latencies
            continue
        dist = Categorical(logits=logits)
        index = dist.sample() if sample else logits.argmax()
        log_probs.append(dist.log_prob(index))
        entropies.append(dist.entropy())
        if sample:
            values.append(policy.value(x))
            steps.append((x.detach(), mask.clone(), int(index)))   # for PPO re-evaluation
        action = decode(int(index))
        if action.kind == KEEP:
            state, reward = apply(problem, state, action), 0.0
            blocked, retried = set(), 0
        else:
            nxt = apply(problem, state, action)
            scored = counter.score(nxt.schedule)
            if safe and scored["valid"] and scored["total_latency"] > latency:
                scored = dict(scored, valid=False, code="slower")
            if scored["valid"]:
                reward = math.log(latency / scored["total_latency"])
                state, latency = nxt, scored["total_latency"]
                latencies = scored["subgraph_latencies"]
                blocked, retried = set(), 0
            elif retried < retries and scored.get("code") != "budget_exhausted":
                blocked.add(int(index))          # same position, choose again
                retried += 1
                reward = -INVALID_PENALTY
            else:
                state, reward = apply(problem, state, Action(KEEP)), -INVALID_PENALTY
                blocked, retried = set(), 0
        rewards.append(reward)
    return dict(state=state, latency=latency, log_probs=log_probs, entropies=entropies,
                values=values, rewards=rewards, steps=steps)
