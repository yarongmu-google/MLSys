"""The simple way to use the trained policy.

    from rl_scheduler import load, schedule

    policy = load()                      # the recommended checkpoint (M4-merge, seed 0)
    result = schedule(problem, policy)   # problem = a contest JSON dict
    result["schedule"]                   # evaluator-format schedule, with subgraph_latencies
    result["speedup"]                    # e.g. 0.84 = 16% faster than the baseline

`schedule` runs the frozen policy with the safety rule on (it never returns a
schedule slower than the baseline) under the shared call cap, and reports
the evaluator calls it used.
"""
from pathlib import Path

import torch

from evaluator import Evaluator
from rl_scheduler.policy import run_episode
from rl_scheduler.train import load_policy
from scheduling import CountedEvaluator, check_rules, default_cap, initial_state

ROOT = Path(__file__).resolve().parents[1]
FINAL = "m4merge-seed0"                       # recommended checkpoint (docs/results/m4, section 9)
SEARCH = (ROOT / "build/rl", ROOT / "docs/results/m4/runs")


def load(run=FINAL):
    """Load a trained policy by run name (e.g. "m4-pen0-seed1") or by folder path."""
    path = Path(run)
    if not (path / "config.json").exists():
        path = next((d / run for d in SEARCH if (d / run / "config.json").exists()), None)
        if path is None:
            raise FileNotFoundError(f"no trained run named {run!r} in build/rl or docs/results/m4/runs")
    return load_policy(path)


def schedule(problem, policy=None, *, safe=True, cap=None, evaluator=None):
    """Schedule one graph with the frozen policy. Returns a dict:

    schedule (evaluator format), latency, baseline_latency, speedup
    (latency / baseline, lower is better), calls (evaluator calls used) and cap.
    """
    policy = policy or load()
    own = evaluator is None
    ev = evaluator or Evaluator(problem)
    try:
        counter = CountedEvaluator(ev, cap if cap is not None else default_cap(problem))
        with torch.no_grad():
            episode = run_episode(problem, counter, policy, sample=False, safe=safe)
        state = episode["state"]
        assert not check_rules(problem, state.schedule, initial_state(ev).schedule)
        result = counter.score(state.schedule)               # cached: no extra call
        out = dict(state.schedule, subgraph_latencies=result["subgraph_latencies"])
        return dict(schedule=out, latency=result["total_latency"],
                    baseline_latency=counter.baseline_latency,
                    speedup=result["total_latency"] / counter.baseline_latency,
                    calls=counter.calls, cap=counter.cap)
    finally:
        if own:
            ev.close()
