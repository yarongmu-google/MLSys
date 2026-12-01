"""Inference memory of the frozen M4 policy, per graph.

    uv run --group rl python -m rl_scheduler.measure_memory --run m4-pen0-seed0

Reports three numbers:
  * model size: parameter bytes and checkpoint file size;
  * per-graph peak of Python-heap memory allocated during one frozen episode
    (tracemalloc: schedules, features, counter cache; excludes the evaluator's
    native backend and torch's C allocations, which are tiny for a 21-wide MLP);
  * whole-process peak resident memory (ru_maxrss) before and after all episodes.
"""
import argparse
import json
from pathlib import Path
import resource
import sys
import tracemalloc

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl_scheduler.policy import run_episode  # noqa: E402
from rl_scheduler.train import TRAIN_BENCHMARKS, Evaluators, load_policy, load_split  # noqa: E402
from scheduling import CountedEvaluator, default_cap  # noqa: E402


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10   # bytes on macOS, KiB on Linux


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="m4-pen0-seed0")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    checkpoint = ROOT / "build/rl" / args.run / "checkpoint.pt"
    policy = load_policy(ROOT / "build/rl" / args.run)
    actor_bytes = sum(p.numel() * p.element_size() for n, p in policy.named_parameters() if not n.startswith("critic"))
    graphs = load_split("transfer") + [
        (f"benchmark/{b}", json.loads((ROOT / f"benchmarks/mlsys-2026-{b}.json").read_text()))
        for b in range(1, 25) if b not in TRAIN_BENCHMARKS]
    evaluators = Evaluators()
    for name, problem in graphs:          # open every evaluator first, so RSS growth is the policy's
        evaluators.get(name, problem).baseline()
    rss_before = max_rss_mb()
    rows = []
    with torch.no_grad():
        for name, problem in graphs:
            counter = CountedEvaluator(evaluators.get(name, problem), default_cap(problem))
            tracemalloc.start()
            run_episode(problem, counter, policy, sample=False)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rows.append(dict(graph=name, ops=len(problem["op_types"]), peak_kb=peak / 1024))
    rss_after = max_rss_mb()
    peaks = sorted(r["peak_kb"] for r in rows)
    largest = max(rows, key=lambda r: r["ops"])
    result = dict(run=args.run, actor_params=sum(p.numel() for n, p in policy.named_parameters() if not n.startswith("critic")),
                  actor_kb=actor_bytes / 1024, checkpoint_kb=checkpoint.stat().st_size / 1024,
                  graphs=len(rows), peak_kb_median=peaks[len(peaks) // 2], peak_kb_max=peaks[-1],
                  peak_kb_largest_graph=dict(graph=largest["graph"], ops=largest["ops"], kb=largest["peak_kb"]),
                  process_max_rss_mb_before=rss_before, process_max_rss_mb_after=rss_after, rows=rows)
    print(f"actor: {result['actor_params']} params, {result['actor_kb']:.1f} KB; checkpoint {result['checkpoint_kb']:.1f} KB")
    print(f"per-graph Python peak: median {result['peak_kb_median']:.0f} KB, max {result['peak_kb_max']:.0f} KB "
          f"(largest graph {largest['graph']}, {largest['ops']} ops: {largest['peak_kb']:.0f} KB)")
    print(f"process peak RSS: {rss_before:.0f} MB before episodes, {rss_after:.0f} MB after")
    out = ROOT / "build/rl" / "inference_memory.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
