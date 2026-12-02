"""Command line for the learned scheduler.

    uv run --group rl python -m rl_scheduler schedule benchmarks/mlsys-2026-6.json
    uv run --group rl python -m rl_scheduler train --preset m4-merge --seed 0
    uv run --group rl python -m rl_scheduler evaluate --safe --runs m4merge-seed0
"""
import json
from pathlib import Path
import sys

USAGE = __doc__


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return
    command, rest = argv[0], argv[1:]
    if command == "train":
        from rl_scheduler.train import main as train
        return train(rest)
    if command == "evaluate":
        from rl_scheduler.evaluate import main as evaluate
        return evaluate(rest)
    if command == "schedule":
        from rl_scheduler.api import FINAL, load, schedule
        if not rest:
            sys.exit("usage: python -m rl_scheduler schedule PROBLEM.json [RUN] [--out SCHEDULE.json]")
        out = rest[rest.index("--out") + 1] if "--out" in rest else None
        names = [a for i, a in enumerate(rest[1:], 1) if a != "--out" and rest[i - 1] != "--out"]
        run = names[0] if names else FINAL
        problem = json.loads(Path(rest[0]).read_text())
        result = schedule(problem, load(run))
        print(f"{rest[0]}: {len(problem['op_types'])} ops, {len(result['schedule']['subgraphs'])} groups, "
              f"{result['speedup']:.3f}x baseline latency, {result['calls']} evaluator calls (cap {result['cap']}), "
              f"policy {run}")
        if out:
            Path(out).write_text(json.dumps(result["schedule"], indent=1) + "\n")
            print(f"wrote {out}")
        return
    sys.exit(f"unknown command {command!r}\n{USAGE}")


if __name__ == "__main__":
    main()
