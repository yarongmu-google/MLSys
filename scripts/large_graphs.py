"""Scaling check: frozen RL policy vs one greedy pass on graphs larger than any we trained on.

    uv run --group rl python scripts/large_graphs.py

Generates 2 graphs per family (4 training families + 2 held-out transfer
families) at each of 300, 600 and 1000 target ops, with the project generator
(seed 4931, separate from the training seed 4930). Runs one greedy pass and the
recommended policy (M4-merge, safety rule) for every seed under the shared cap.
Writes docs/results/m4/large_graphs.json.
"""
import hashlib
import json
import math
from pathlib import Path
from random import Random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluator import Evaluator  # noqa: E402
from generator.families import generate_problem  # noqa: E402
from rl_scheduler.api import load, schedule  # noqa: E402
from rl_scheduler.train import greedy_reference  # noqa: E402

FAMILIES = ("residual_mlp", "gated_mlp", "fanout", "mixed", "attention", "pointwise_dag")
TRANSFER = {"attention", "pointwise_dag"}
SIZES = (300, 600, 1000)
RUNS = ("m4merge-seed0", "m4merge-seed1", "m4merge-seed2")
SEED = 4931


def graphs():
    for size in SIZES:
        for family in FAMILIES:
            for i in range(2):
                digest = hashlib.sha256(f"{SEED}/large/{family}/{size}/{i}".encode()).digest()
                rng = Random(int.from_bytes(digest[:8], "big"))
                yield family, size, generate_problem(family, size, rng)


def geomean(values):
    return math.exp(sum(map(math.log, values)) / len(values))


def main():
    policies = {run: load(run) for run in RUNS}
    rows = []
    for family, size, problem in graphs():
        ops = len(problem["op_types"])
        with Evaluator(problem) as ev:
            start = time.perf_counter()
            g = greedy_reference(problem, ev)
            greedy_seconds = time.perf_counter() - start
            row = dict(family=family, target=size, ops=ops, transfer=family in TRANSFER,
                       greedy=dict(ratio=g["ratio"], calls=g["calls"], seconds=greedy_seconds), rl={})
            for run, policy in policies.items():
                start = time.perf_counter()
                r = schedule(problem, policy, evaluator=ev)
                row["rl"][run] = dict(ratio=r["speedup"], calls=r["calls"], seconds=time.perf_counter() - start)
        rows.append(row)
        rl = geomean([v["ratio"] for v in row["rl"].values()])
        print(f"{family:<14} {ops:>5} ops  greedy {g['ratio']:.3f} ({g['calls']} calls)  "
              f"RL {rl:.3f} ({sum(v['calls'] for v in row['rl'].values()) / 3:.0f} calls)", flush=True)
    summary = {}
    for size in SIZES:
        for group, keep in (("familiar", False), ("transfer", True)):
            sel = [r for r in rows if r["target"] == size and r["transfer"] == keep]
            rl = [v["ratio"] for r in sel for v in r["rl"].values()]
            summary[f"{size}/{group}"] = dict(
                graphs=len(sel), mean_ops=sum(r["ops"] for r in sel) / len(sel),
                greedy=geomean([r["greedy"]["ratio"] for r in sel]),
                greedy_calls=sum(r["greedy"]["calls"] for r in sel) / len(sel),
                rl=geomean(rl), rl_calls=sum(v["calls"] for r in sel for v in r["rl"].values()) / len(rl),
                rl_worst=max(rl))
    for k, v in summary.items():
        print(f"{k:<16} {v['graphs']} graphs, ~{v['mean_ops']:.0f} ops: greedy {v['greedy']:.3f} "
              f"({v['greedy_calls']:.0f} calls), RL {v['rl']:.3f} ({v['rl_calls']:.0f} calls), "
              f"RL/greedy {v['rl'] / v['greedy']:.3f}, RL worst {v['rl_worst']:.3f}")
    out = ROOT / "docs/results/m4/large_graphs.json"
    out.write_text(json.dumps(dict(seed=SEED, runs=RUNS, summary=summary, rows=rows), indent=1) + "\n")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
