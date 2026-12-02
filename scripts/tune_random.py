"""Tune M1 random search on the tuning splits only (synthetic validation + released benchmarks).

    uv run python scripts/tune_random.py                 # full grid, 3 seeds
    uv run python scripts/tune_random.py --jobs 4

Every run uses the shared counter (repeats free, invalid counted) with cap =
8 x ops. Settings: scoring mode (check), and the move-kind weights for KEEP
and FUSE (RETILE weight is 1). The grid is small on purpose: the tuning effort
is reported next to greedy's (docs/results/m1/README.md). The chosen setting
goes into experiments/main.json; held-out splits are only run by the runner.
Writes docs/results/m1/validation_results.json.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluator import Evaluator  # noqa: E402
from experiments.splits import problems  # noqa: E402
from scheduling import CountedEvaluator, check_rules, default_cap, initial_state, random_search  # noqa: E402

GRID = [dict(check=check, keep=keep, fuse=fuse)
        for check, keep, fuse in itertools.product(("step", "end"), (1, 3), (1, 3))]
SEEDS = (0, 1, 2)


def geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


def one(job):
    name, problem, settings, seed = job
    with Evaluator(problem) as evaluator:
        counter = CountedEvaluator(evaluator, default_cap(problem))
        result = random_search(problem, counter, seed=seed, **settings)
        assert not check_rules(problem, result["schedule"], initial_state(evaluator).schedule), name
    return dict(graph=name, ops=len(problem["op_types"]), seed=seed,
                **{k: result[k] for k in ("ratio", "calls", "invalid", "samples", "exhausted", "seconds")})


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", type=Path, default=ROOT / "build/synthetic")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/results/m1/validation_results.json")
    args = parser.parse_args(argv)
    graphs = [(path, problem) for split in ("validation", "released")
              for path, _, problem in problems(args.synthetic, split)]
    ops = sum(len(problem["op_types"]) for _, problem in graphs)
    results = dict(splits=["validation", "released"], graphs=len(graphs), cap_per_op=8, seeds=list(SEEDS), runs=[])
    if args.out.exists():                 # resume: keep finished settings
        results["runs"] = json.loads(args.out.read_text())["runs"]
    done = [run["settings"] for run in results["runs"]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        for settings in GRID:
            if settings in done:
                continue
            jobs = [(name, problem, settings, seed) for seed in SEEDS for name, problem in graphs]
            rows = list(pool.map(one, jobs, chunksize=8))
            per_seed = [geomean([r["ratio"] for r in rows if r["seed"] == seed]) for seed in SEEDS]
            summary = dict(ratio_median=median(per_seed), ratio_per_seed=per_seed,
                           calls_per_op=sum(r["calls"] for r in rows) / (ops * len(SEEDS)),
                           invalid_share=sum(r["invalid"] for r in rows) / max(1, sum(r["calls"] for r in rows)),
                           calls_total=sum(r["calls"] for r in rows),
                           ms_per_graph=1000 * median(r["seconds"] for r in rows))
            results["runs"].append(dict(settings=settings, summary=summary, rows=rows))
            print(settings, f"{summary['ratio_median']:.4f}x", " / ".join(f"{v:.4f}" for v in per_seed),
                  f"{summary['calls_per_op']:.2f} calls/op  invalid {summary['invalid_share']:.0%}", flush=True)
            args.out.write_text(json.dumps(results, indent=1) + "\n")
    best = min(results["runs"], key=lambda run: run["summary"]["ratio_median"])
    results["chosen"] = best["settings"]
    results["tuning_calls"] = sum(run["summary"]["calls_total"] for run in results["runs"])
    print("chosen", best["settings"], "tuning calls", results["tuning_calls"])
    args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
