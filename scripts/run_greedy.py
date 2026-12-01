"""Run M2 (bounded joint greedy) and its fusion-only / tile-only variants.

    uv run python scripts/run_greedy.py --split validation --shortlist 1 2 3 4 5
    uv run python scripts/run_greedy.py --split transfer --shortlist 2
    uv run python scripts/run_greedy.py --split official --shortlist 2

Every run uses the shared counter (repeats free, invalid counted) with cap =
--cap-per-op x ops (default 8, the shared cap). The shortlist is tuned on
validation only; transfer and official are run once with the chosen value.
Writes docs/results/m2/<split>_results.json (or --out).
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluator import Evaluator  # noqa: E402
from scheduling import CountedEvaluator, check_rules, greedy, initial_state  # noqa: E402

TRAIN_BENCHMARKS = (1, 5, 9, 13, 17)   # used to train M4; never scored here
VARIANTS = {"joint": None, "fuse_only": {"keep", "fuse"}, "tile_only": {"keep", "retile"}}


def load_graphs(split, synthetic):
    if split == "official":
        graphs = [(f"benchmark/{b}", json.loads((ROOT / f"benchmarks/mlsys-2026-{b}.json").read_text()))
                  for b in range(1, 25) if b not in TRAIN_BENCHMARKS]
        return graphs, {name: "official" for name, _ in graphs}
    manifest = json.loads((synthetic / "manifest.json").read_text())
    rows = manifest["splits"][split]
    graphs = [(f"{split}/{r['path'].split('/')[-1]}", json.loads((synthetic / r["path"]).read_text()))
              for r in rows]
    return graphs, {f"{split}/{r['path'].split('/')[-1]}": r["family"] for r in rows}


def geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


def summarize(rows, family):
    ops = sum(r["ops"] for r in rows)
    by_family = defaultdict(list)
    for r in rows:
        by_family[family[r["graph"]]].append(r["ratio"])
    return dict(ratio=geomean([r["ratio"] for r in rows]), worst=max(r["ratio"] for r in rows),
                calls_per_op=sum(r["calls"] for r in rows) / ops,
                invalid_per_op=sum(r["invalid"] for r in rows) / ops,
                finished=sum(r["finished"] for r in rows), graphs=len(rows),
                ms_per_graph=1000 * sum(r["seconds"] for r in rows) / len(rows),
                evaluator_ms_per_graph=1000 * sum(r["wall_time"] for r in rows) / len(rows),
                by_family={f: geomean(v) for f, v in sorted(by_family.items())})


def run(graphs, shortlist, allowed, cap_per_op):
    rows = []
    for name, problem in graphs:
        ev = Evaluator(problem)
        try:
            counter = CountedEvaluator(ev, cap_per_op * len(problem["op_types"]))
            r = greedy(problem, counter, shortlist=shortlist, allowed=allowed)
            assert not check_rules(problem, r["schedule"], initial_state(ev).schedule), name
        finally:
            ev.close()
        rows.append(dict(graph=name, ops=len(problem["op_types"]), groups=len(r["schedule"]["subgraphs"]),
                         **{k: r[k] for k in ("ratio", "latency", "calls", "invalid", "cap", "exhausted",
                                              "finished", "seconds", "wall_time")}))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, help="validation, transfer, or official")
    parser.add_argument("--shortlist", type=int, nargs="+", default=[5],
                        help="tiles tried per move kind (1-5; 5 = every tile)")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--cap-per-op", type=int, default=8)
    parser.add_argument("--synthetic", type=Path, default=ROOT / "build/synthetic")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    graphs, family = load_graphs(args.split, args.synthetic)
    results = dict(split=args.split, graphs=len(graphs), cap_per_op=args.cap_per_op, runs={})
    for k in args.shortlist:
        for variant in args.variants:
            rows = run(graphs, k, VARIANTS[variant], args.cap_per_op)
            s = summarize(rows, family)
            results["runs"][f"k{k}-{variant}"] = dict(shortlist=k, variant=variant, summary=s, rows=rows)
            print(f"k={k} {variant:<10} {s['ratio']:.4f}x  worst {s['worst']:.3f}  "
                  f"{s['calls_per_op']:.2f} calls/op  finished {s['finished']}/{s['graphs']}  "
                  f"{s['ms_per_graph']:.0f} ms/graph  "
                  + " ".join(f"{f}={v:.3f}" for f, v in s["by_family"].items()), flush=True)
    out = args.out or ROOT / "docs/results/m2" / f"{args.split}_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"saved {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    main()
