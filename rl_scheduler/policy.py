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

from scheduling import KEEP, Action, apply, decode, encode, initial_state, legal_actions, num_actions
from scheduling.actions import _boundary_outputs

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


def mask_for(problem, state):
    mask = torch.zeros(num_actions(), dtype=torch.bool)
    for action in legal_actions(problem, state):
        mask[encode(action)] = True
    return mask


def run_episode(problem, counter, policy, *, sample, topk=None, allowed=None):
    """Build one schedule. Returns a dict with state, latency and training traces.

    sample=True samples moves (training). sample=False is frozen inference:
    with topk=None it takes the most likely move; with topk=k it scores the k
    most likely non-KEEP moves and keeps the best one only if it does not make
    the schedule slower (k calls per position at most). `allowed` restricts
    move kinds, e.g. {"keep", "fuse"} for the action-space ablation.
    """
    state = initial_state(counter.evaluator)
    policy.prepare(problem)
    result = counter.score(state.schedule)          # baseline: free
    latency = result["total_latency"]
    latencies = result["subgraph_latencies"]
    log_probs, entropies, values, rewards = [], [], [], []
    while not state.done and not counter.exhausted:
        x = policy.inputs(problem, state, latencies)
        mask = mask_for(problem, state)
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
        action = decode(int(index))
        if action.kind == KEEP:
            state, reward = apply(problem, state, action), 0.0
        else:
            nxt = apply(problem, state, action)
            scored = counter.score(nxt.schedule)
            if scored["valid"]:
                reward = math.log(latency / scored["total_latency"])
                state, latency = nxt, scored["total_latency"]
                latencies = scored["subgraph_latencies"]
            else:
                state, reward = apply(problem, state, Action(KEEP)), -INVALID_PENALTY
        rewards.append(reward)
    return dict(state=state, latency=latency, log_probs=log_probs, entropies=entropies,
                values=values, rewards=rewards)
