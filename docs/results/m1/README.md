# M1 random search and upper-bound reference (#7): handoff, work in progress

Started by Nam (with Claude) on 2026-12-01 because #7 had not started; handed to Giang to finish.
Code and tests are done. Tuning and held-out runs are partly done (status below).

## What exists

- `scheduling/random_search.py`
  - `random_search(problem, counter, seed, check, keep, retile, fuse)`: **M1**. Independent seeded
    rollouts over the shared moves (KEEP / RETILE / FUSE, `scheduling/actions.py`) until the shared cap
    (8 × ops) or until `patience` rollouts in a row cost no new call. Returns the best valid schedule.
    `check="step"` scores each RETILE/FUSE as taken and turns an invalid one into KEEP; `check="end"`
    scores only the finished schedule (one call per sample, may be invalid). `keep`/`retile`/`fuse` are
    move-kind weights; the tile is uniform over the catalog.
  - `upper_bound(problem, counter, seed, epsilon)`: **reference ceiling, not a competing method**. Greedy
    at every shortlist k = 5…1 on one counter, then mutation search from the best move sequence (each move
    redrawn with probability ε = 0.1), keeping ties, until its cap. Registered with 10 × the common cap.
- `experiments/methods.py`: `random` (M1) and `upper_bound` registered in `METHODS`.
- `scripts/tune_random.py`: M1 tuning on **validation + released** only (cap 8 × ops, seeds 0/1/2).
  Grid: check ∈ {step, end} × keep ∈ {1, 3} × fuse ∈ {1, 3}, RETILE weight 1. Resumable: writes
  `validation_results.json` after each setting and skips finished ones.
- Tests: `tests/test_random_search.py` (determinism per seed, cap stops at exactly the cap and keeps the
  best valid schedule, step rollouts always valid, replays are free, fuse=0 never fuses, upper bound ≤
  greedy at every k) and two additions to `tests/test_experiments.py`.

## Status

### Tuning (validation 100 + released 5 graphs, 3 seeds, geomean latency ÷ default, median over seeds)

| check | keep | fuse | ratio | per seed | invalid share |
|---|---|---|---|---|---|
| step | 1 | 1 | 0.918 | 0.920 / 0.918 / 0.915 | 10% |
| step | 1 | 3 | 0.894 | 0.894 / 0.898 / 0.893 | 12% |
| step | 3 | 1 | 0.918 | 0.918 / 0.921 / 0.914 | 10% |
| step | 3 | 3 | 0.896 | 0.896 / 0.905 / 0.894 | 12% |
| end | 1 | 1 | 0.902 | 0.905 / 0.902 / 0.897 | 36% |
| end | 1 | 3 | **0.875** | 0.872 / 0.875 / 0.881 | 42% |
| end | 3 | 1 | not run yet | | |
| end | 3 | 3 | not run yet | | |

The two `end` rows come from a first run that timed out before saving; the script is deterministic, so
rerunning reproduces them. All settings use the full 8 calls/op. For comparison, M2 greedy k = 3 reaches
0.703 on validation at 2.55 calls/op. **Next:** finish the grid
(`uv run python scripts/tune_random.py`, ~6 min per setting on 4 cores), freeze the best, add M1 to
`experiments/main.json`:

```json
{"name": "M1 random search", "method": "random", "seeds": [0, 1, 2], "settings": {"check": "end", "keep": 1, "fuse": 3}}
```

(replace the settings with the winner) and the upper bound:

```json
{"name": "Upper bound (10x cap)", "method": "upper_bound", "seeds": [0], "settings": {"multiplier": 10}}
```

Tuning effort to report next to greedy's: greedy's validation sweep used 66,340 calls for the joint
k = 1…5 runs (144,315 with the fusion-only/tile-only variants). M1's grid uses about 8 × ops × 105 graphs
× 3 seeds per setting (see `tuning_calls` in `validation_results.json` once complete).

### Held-out runs through the runner (cap 8 × ops)

Official (19 withheld benchmarks), done for M0, M2 and the upper bound (`official_runner_rows.jsonl`,
config `official_runner_config.json`, M4 left out because torch was unavailable in the cloud sandbox).
Latency ÷ default (report Table 2 convention):

| Method | Runs | Median | IQR | Geomean | Calls/op |
|---|---|---|---|---|---|
| M2 tuned greedy (k = 3) | 19 | 0.855 | 0.722–0.939 | 0.829 | 2.41 |
| Upper bound (10 × cap) | 19 | 0.855 | 0.701–0.939 | 0.826 | 79.2 |
| M1 random search | 19 × 3 | not run yet | | | 8 × ops |

M2 reproduces the report exactly. The upper bound only gains 0.3% over greedy at 33× its calls, so
greedy is close to the best this move space reaches on the official graphs (consistent with the
exhaustive check on ≤ 8-op graphs in `docs/results/m4/optimality_gap.txt`).

**Next:** after adding M1 to `main.json`, run `uv run --group rl python -m experiments` (rows resume, so
only the new methods run; delete `build/results/` first if the config changed otherwise). The upper bound
takes ~5 s per official graph and longer on large synthetic graphs. Then fill the report's M1 and upper-bound
rows (Tables 1 and 3, Figure 1) and the README's reproduction checkbox.
