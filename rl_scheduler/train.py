"""Train the transferable REINFORCE policy (M4) and pick a checkpoint on validation.

    uv run --group rl python -m rl_scheduler.train --seed 0 --name m4-pen0-seed0

Trains on the synthetic train split plus released benchmarks 1, 5, 9, 13, 17.
Validation (unseen familiar-family graphs) chooses the checkpoint. The transfer
split and the other 19 benchmarks are never touched here.
Writes build/rl/<name>/: checkpoint.pt, config.json, history.json.
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluator import Evaluator  # noqa: E402
from scheduling import (KEEP, TILE_SCALES, Action, CountedEvaluator, apply, check_rules,  # noqa: E402
                        default_cap, initial_state, legal_actions)
from rl_scheduler.policy import NUM_FEATURES, Policy, run_episode  # noqa: E402

TRAIN_BENCHMARKS = (1, 5, 9, 13, 17)

# Named training setups, so nobody has to remember the flags.
PRESETS = {
    "m4": dict(model="mlp"),                                               # local MLP
    "m4-merge": dict(model="merge", retries=2, invalid_penalty=0.02),     # recommended
    "m4-go": dict(model="go", lr=3e-4, clip=1.0),                         # GO-style encoder
    "m4-merge-ppo": dict(model="merge", retries=2, invalid_penalty=0.02, algo="ppo", lr=3e-4),
}


def make_policy(model="mlp", hidden=64, retries=0):
    if model == "go":
        from rl_scheduler.go_policy import GOPolicy
        policy = GOPolicy(hidden)
    elif model == "merge":
        from rl_scheduler.policy import MergePolicy
        policy = MergePolicy(hidden)
    else:
        policy = Policy(hidden)
    policy.retries = retries
    return policy


def load_policy(run_dir):
    """Load a trained checkpoint with the architecture recorded in its config."""
    config = json.loads((Path(run_dir) / "config.json").read_text())
    policy = make_policy(config.get("model", "mlp"), config.get("hidden", 64), config.get("retries", 0))
    policy.load_state_dict(torch.load(Path(run_dir) / "checkpoint.pt"))
    policy.eval()
    return policy


def load_split(split, synthetic=ROOT / "build/synthetic"):
    manifest = json.loads((synthetic / "manifest.json").read_text())
    return [(f"{split}/{row['path'].split('/')[-1]}",
             json.loads((synthetic / row["path"]).read_text()))
            for row in manifest["splits"][split]]


def training_graphs():
    graphs = load_split("train")
    for b in TRAIN_BENCHMARKS:
        graphs.append((f"benchmark/{b}", json.loads((ROOT / f"benchmarks/mlsys-2026-{b}.json").read_text())))
    return graphs


class Evaluators(dict):
    """One open Evaluator per graph, reused across episodes."""

    def get(self, name, problem):
        if name not in self:
            self[name] = Evaluator(problem)
        return self[name]


def evaluate_policy(policy, graphs, evaluators, *, topk=None, allowed=None, safe=False):
    """Frozen pass on each graph. Returns per-graph rows."""
    rows = []
    with torch.no_grad():
        for name, problem in graphs:
            ev = evaluators.get(name, problem)
            counter = CountedEvaluator(ev, default_cap(problem))
            start = time.perf_counter()
            episode = run_episode(problem, counter, policy, sample=False, topk=topk, allowed=allowed, safe=safe)
            state, latency = episode["state"], episode["latency"]
            seconds = time.perf_counter() - start
            assert not check_rules(problem, state.schedule, initial_state(ev).schedule)
            rows.append(dict(graph=name, ops=len(problem["op_types"]),
                             ratio=latency / counter.baseline_latency,
                             calls=counter.calls, invalid=counter.invalid, seconds=seconds))
    return rows


def greedy_reference(problem, ev):
    """One greedy pass under the same cap: best scored move at each step."""
    counter = CountedEvaluator(ev, default_cap(problem))
    state = initial_state(ev)
    latency = counter.baseline_latency
    while not state.done and not counter.exhausted:
        best = (latency, None)
        for action in legal_actions(problem, state):
            nxt = apply(problem, state, action)
            r = counter.score(nxt.schedule)
            if r["valid"] and r["total_latency"] <= best[0]:
                best = (r["total_latency"], nxt)
        if best[1] is None:   # no valid move improved or tied: KEEP
            best = (latency, apply(problem, state, Action(KEEP)))
        latency, state = best
    return dict(ratio=latency / counter.baseline_latency, calls=counter.calls)


def ppo_update(policy, optimizer, steps, old_log_probs, old_values, returns, args):
    """PPO: several clipped passes over one batch of episodes (Schulman et al., 2017)."""
    x = torch.stack([s[0] for s in steps])
    masks = torch.stack([s[1] for s in steps])
    actions = torch.tensor([s[2] for s in steps])
    old_log_probs, old_values = old_log_probs.detach(), old_values.detach()
    adv = returns - old_values
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = len(steps)
    for _ in range(args.ppo_epochs):
        order = torch.randperm(n)
        for start in range(0, n, args.minibatch):
            idx = order[start:start + args.minibatch]
            logits = policy(x[idx]).masked_fill(~masks[idx], -torch.inf)
            dist = Categorical(logits=logits)
            log_probs = dist.log_prob(actions[idx])
            ratio = torch.exp(log_probs - old_log_probs[idx])
            surrogate = torch.min(ratio * adv[idx],
                                  torch.clamp(ratio, 1 - args.ppo_clip, 1 + args.ppo_clip) * adv[idx])
            value_loss = ((policy.value(x[idx]) - returns[idx]) ** 2).mean()
            loss = -surrogate.mean() + args.critic * value_loss - args.entropy * dist.entropy().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.clip or 0.5)
            optimizer.step()


def geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train M4. Easiest: --preset m4-merge --seed 0",
        epilog="Presets: " + "; ".join(f"{k} = {v}" for k, v in PRESETS.items()))
    parser.add_argument("--preset", choices=sorted(PRESETS), default=None,
                        help="named setup; individual flags below still override it")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--model", choices=("mlp", "go", "merge"), default="mlp",
                        help="mlp = M4 local features; go = M4-GO graph encoder; merge = M4 + merge features")
    parser.add_argument("--retries", type=int, default=0,
                        help="after a rejected move, choose again at the same position up to N times")
    parser.add_argument("--critic", type=float, default=0.5, help="value-loss weight (0 = batch-normalized returns)")
    parser.add_argument("--topk", type=int, default=None,
                        help="validation inference: score the k most likely moves (None = argmax)")
    parser.add_argument("--clip", type=float, default=None, help="max gradient norm (None = no clipping)")
    parser.add_argument("--algo", choices=("reinforce", "ppo"), default="reinforce",
                        help="reinforce = one update per batch; ppo = clipped updates, several passes per batch")
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--ppo-clip", type=float, default=0.2)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--invalid-penalty", type=float, default=0.0)
    parser.add_argument("--name", default=None)
    parser.add_argument("--limit", type=int, default=None, help="smoke test: use only N graphs per split")
    preset, _ = parser.parse_known_args(argv)
    if preset.preset:
        parser.set_defaults(**PRESETS[preset.preset])
    args = parser.parse_args(argv)
    if args.algo == "ppo" and args.model == "go":
        parser.error("--algo ppo is implemented for the mlp and merge models")
    name = args.name or f"{args.preset or 'm4-' + args.model}-seed{args.seed}"
    out = ROOT / "build/rl" / name
    out.mkdir(parents=True, exist_ok=True)

    import rl_scheduler.policy as policy_module
    policy_module.INVALID_PENALTY = args.invalid_penalty
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    train, validation = training_graphs(), load_split("validation")
    if args.limit:
        train, validation = train[-args.limit:], validation[:args.limit]
    evaluators = Evaluators()
    policy = make_policy(args.model, args.hidden, args.retries)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    config = dict(vars(args), name=name, num_features=NUM_FEATURES, tile_scales=TILE_SCALES,
                  train_graphs=len(train), train_benchmarks=TRAIN_BENCHMARKS,
                  validation_graphs=len(validation), calls_per_op_cap=8,
                  evaluator=Evaluator(train[0][1]).configuration["model_id"])

    reference = [greedy_reference(p, evaluators.get(n, p)) for n, p in validation]
    greedy_ratio = geomean([r["ratio"] for r in reference])
    print(f"validation greedy reference: {greedy_ratio:.4f}x baseline, "
          f"{sum(r['calls'] for r in reference) / sum(len(p['op_types']) for _, p in validation):.2f} calls/op",
          flush=True)

    history, best = [], None
    train_calls, train_seconds = 0, 0.0
    for epoch in range(args.epochs):
        order = train[:]
        random.shuffle(order)
        start = time.perf_counter()
        for b in range(0, len(order), args.batch):
            log_probs, entropies, values, batch_returns, steps = [], [], [], [], []
            for name_, problem in order[b:b + args.batch]:
                counter = CountedEvaluator(evaluators.get(name_, problem), default_cap(problem))
                episode = run_episode(problem, counter, policy, sample=True)
                train_calls += counter.calls
                returns, g = [], 0.0
                for r in reversed(episode["rewards"]):
                    g += r
                    returns.append(g)
                returns.reverse()
                log_probs += episode["log_probs"]
                entropies += episode["entropies"]
                values += episode["values"]
                steps += episode["steps"]
                batch_returns += returns
            if not log_probs:
                continue
            returns = torch.tensor(batch_returns)
            if args.algo == "ppo":
                ppo_update(policy, optimizer, steps, torch.stack(log_probs), torch.stack(values), returns, args)
                continue
            if args.critic > 0:
                values = torch.stack(values)
                adv = returns - values.detach()
                adv = adv / (adv.std() + 1e-8)
                critic_loss = ((values - returns) ** 2).mean()
            else:
                adv = (returns - returns.mean()) / (returns.std() + 1e-8)
                critic_loss = torch.tensor(0.0)
            loss = (-(torch.stack(log_probs) * adv).mean() - args.entropy * torch.stack(entropies).mean()
                    + args.critic * critic_loss)
            optimizer.zero_grad()
            loss.backward()
            if args.clip:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), args.clip)
            optimizer.step()
        train_seconds += time.perf_counter() - start

        rows = evaluate_policy(policy, validation, evaluators, topk=args.topk)
        ratio = geomean([r["ratio"] for r in rows])
        entry = dict(epoch=epoch + 1, validation_ratio=ratio,
                     validation_calls_per_op=sum(r["calls"] for r in rows) / sum(r["ops"] for r in rows),
                     train_calls=train_calls, train_seconds=train_seconds)
        history.append(entry)
        print(f"epoch {epoch + 1}: validation {ratio:.4f}x baseline "
              f"(greedy {greedy_ratio:.4f}x), {entry['validation_calls_per_op']:.2f} calls/op, "
              f"train calls {train_calls}, {train_seconds:.0f}s", flush=True)
        if best is None or ratio < best["validation_ratio"]:
            best = entry
            torch.save(policy.state_dict(), out / "checkpoint.pt")

    config.update(best_epoch=best["epoch"], best_validation_ratio=best["validation_ratio"],
                  validation_greedy_ratio=greedy_ratio,
                  offline_train_calls=train_calls, offline_train_seconds=train_seconds)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"best epoch {best['epoch']}: {best['validation_ratio']:.4f}x; saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
