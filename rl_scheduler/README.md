# rl_scheduler: the learned scheduler (M4)

## Use it

```python
import json
from rl_scheduler import load, schedule

problem = json.load(open("benchmarks/mlsys-2026-6.json"))
result = schedule(problem)          # recommended model, safety rule on
result["schedule"]                  # evaluator-format schedule (with subgraph_latencies)
result["speedup"], result["calls"]  # e.g. 0.722 (x baseline latency), 17 evaluator calls
```

`load("m4-pen0-seed1")` picks another trained run (from `build/rl/` or `docs/results/m4/runs/`).
`schedule(problem, policy, safe=False)` turns the safety rule off.

From the terminal:

```bash
uv run --group rl python -m rl_scheduler schedule benchmarks/mlsys-2026-6.json --out schedule.json
```

## Train it

```bash
uv run python -m generator --output build/synthetic        # once
uv run --group rl python -m rl_scheduler train --preset m4-merge --seed 0
```

| Preset | What it is |
|---|---|
| `m4` | local-feature MLP, actor-critic |
| `m4-merge` | **recommended**: m4 + "what if I merge" memory features + retry after a rejected move |
| `m4-go` | m4 with a GO-style GraphSAGE + Transformer encoder (didn't help) |

Any flag (`--epochs`, `--lr`, ...) still overrides the preset. Runs are saved to `build/rl/<preset>-seed<N>/`.

## Evaluate it (frozen, held-out data)

```bash
uv run --group rl python -m rl_scheduler evaluate --safe --runs m4-merge-seed0                 # transfer split
uv run --group rl python -m rl_scheduler evaluate --safe --split official --runs m4-merge-seed0
```

Results, checkpoints and the full history are in `docs/results/m4/README.md`.

## Files

| File | Contents |
|---|---|
| `api.py` | `load()` and `schedule()` |
| `policy.py` | features, M4 / M4-merge networks, `run_episode` (one pass over a graph) |
| `go_policy.py` | M4-GO encoder |
| `train.py` | training loop, presets, greedy reference |
| `evaluate.py` | frozen evaluation with fuse-only / tile-only ablation |
| `measure_memory.py` | inference memory per graph |
