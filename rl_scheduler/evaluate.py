"""One frozen run of trained M4 checkpoints on the held-out transfer split.

    uv run --group rl python -m rl_scheduler.evaluate --runs m4-pen0-seed0 m4-pen0-seed1 m4-pen0-seed2

Runs each checkpoint frozen (argmax, no learning) under the shared cap, three
ways: all moves, fuse-only (KEEP + FUSE) and tile-only (KEEP + RETILE). Also
runs one greedy pass as a reference. Writes build/rl/transfer_results.json.
Run it once; don't tune anything against its output.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl_scheduler.policy import Policy  # noqa: E402
from rl_scheduler.train import Evaluators, evaluate_policy, geomean, greedy_reference, load_split  # noqa: E402

VARIANTS = {"full": None, "fuse_only": {"keep", "fuse"}, "tile_only": {"keep", "retile"}}


def summarize(rows):
    ops = sum(r["ops"] for r in rows)
    return dict(ratio=geomean([r["ratio"] for r in rows]),
                worst=max(r["ratio"] for r in rows),
                calls_per_op=sum(r["calls"] for r in rows) / ops,
                ms_per_graph=1000 * sum(r.get("seconds", 0) for r in rows) / len(rows))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--split", default="transfer")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    manifest = json.loads((ROOT / "build/synthetic/manifest.json").read_text())
    family = {f"{args.split}/{r['path'].split('/')[-1]}": r["family"] for r in manifest["splits"][args.split]}
    graphs = load_split(args.split)
    evaluators = Evaluators()

    greedy = [dict(graph=n, ops=len(p["op_types"]), **greedy_reference(p, evaluators.get(n, p)))
              for n, p in graphs]
    results = dict(split=args.split, graphs=len(graphs), greedy=dict(summary=summarize(greedy), rows=greedy),
                   runs={})
    print(f"{'greedy':<28} {results['greedy']['summary']['ratio']:.4f}x  "
          f"{results['greedy']['summary']['calls_per_op']:.2f} calls/op")
    for run in args.runs:
        policy = Policy()
        policy.load_state_dict(torch.load(ROOT / "build/rl" / run / "checkpoint.pt"))
        policy.eval()
        results["runs"][run] = {}
        for variant, allowed in VARIANTS.items():
            rows = evaluate_policy(policy, graphs, evaluators, allowed=allowed)
            s = summarize(rows)
            by_family = defaultdict(list)
            for r in rows:
                by_family[family[r["graph"]]].append(r["ratio"])
            s["by_family"] = {f: geomean(v) for f, v in by_family.items()}
            results["runs"][run][variant] = dict(summary=s, rows=rows)
            print(f"{run + ' ' + variant:<28} {s['ratio']:.4f}x  {s['calls_per_op']:.2f} calls/op  "
                  f"worst {s['worst']:.3f}  {s['ms_per_graph']:.0f} ms/graph  "
                  + " ".join(f"{f}={v:.3f}" for f, v in s["by_family"].items()))
    g_by_family = defaultdict(list)
    for r in greedy:
        g_by_family[family[r["graph"]]].append(r["ratio"])
    results["greedy"]["summary"]["by_family"] = {f: geomean(v) for f, v in g_by_family.items()}
    print("greedy by family:", {f: round(v, 3) for f, v in results["greedy"]["summary"]["by_family"].items()})
    out = ROOT / "build/rl" / f"{args.split}_results.json"
    out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
