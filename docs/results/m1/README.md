# M1 random search and upper-bound reference (#7)

Started by Nam (with Claude) on 2026-12-01, handed to Giang, finished for Giang by Nam (with Claude)
on 2026-12-01. M1 was tuned on validation + released only. Held-out splits were run only through the
experiments runner, with the frozen setting.

## What exists

- `scheduling/random_search.py`
  - `random_search(problem, counter, seed, check, keep, retile, fuse)`: **M1**. Independent seeded
    rollouts over the shared moves (KEEP / RETILE / FUSE, `scheduling/actions.py`). They continue until
    the shared cap (8 × ops), or until `patience` rollouts in a row cost no new call. Returns the best
    valid schedule.
    `check="step"` scores each RETILE/FUSE as it is taken and turns an invalid one into KEEP.
    `check="end"` scores only the finished schedule (one call per sample, which may be invalid).
    `keep`/`retile`/`fuse` are move-kind weights. The tile is drawn uniformly from the catalog.
  - `upper_bound(problem, counter, seed, epsilon)`: **reference ceiling, not a competing method**.
    1. Greedy at every shortlist k = 5…1 on one counter.
    2. Mutation search from the best move sequence until its cap. Each move is redrawn with
       probability ε = 0.1, and ties are kept.

    It is registered with 10 × the common cap.
- `experiments/methods.py`: `random` (M1) and `upper_bound` registered in `METHODS`.
- `experiments/main.json`: `M1 random search` (seeds 0/1/2, the chosen setting below) and
  `Upper bound (10x cap)` (seed 0, `multiplier` 10).
- `scripts/tune_random.py`: M1 tuning on **validation + released** only (cap 8 × ops, seeds 0/1/2).
  It is resumable and writes `validation_results.json`.
- Tests: `tests/test_random_search.py` checks:
  - determinism per seed
  - the cap stops at exactly the cap and keeps the best valid schedule
  - step rollouts are always valid
  - replays are free
  - fuse=0 never fuses
  - the upper bound is ≤ greedy at every k

  Two more tests are in `tests/test_experiments.py`.

## Tuning (validation 100 + released 5 graphs, 3 seeds)

Ratio = geomean latency ÷ default over the 105 graphs, median over seeds. All settings use the full
8 calls/op.

| check | keep | fuse | ratio | per seed | invalid share | median ms/graph |
|---|---|---|---|---|---|---|
| step | 1 | 1 | 0.918 | 0.920 / 0.918 / 0.915 | 10% | 145 |
| step | 1 | 3 | 0.894 | 0.894 / 0.898 / 0.893 | 12% | 133 |
| step | 3 | 1 | 0.918 | 0.918 / 0.921 / 0.914 | 10% | 274 |
| step | 3 | 3 | 0.896 | 0.896 / 0.905 / 0.894 | 12% | 254 |
| end | 1 | 1 | 0.902 | 0.905 / 0.902 / 0.897 | 36% | 977 |
| end | 1 | 3 | **0.875** | 0.872 / 0.875 / 0.881 | 42% | 596 |
| end | 3 | 1 | 0.913 | 0.913 / 0.910 / 0.913 | 32% | 614 |
| end | 3 | 3 | 0.884 | 0.884 / 0.897 / 0.878 | 38% | 584 |

(ms/graph is wall time on a shared machine, so treat it as rough.)

**Chosen: `{"check": "end", "keep": 1, "fuse": 3}`.** Scoring only finished schedules and favouring
fusion works best. Over 40% of samples are invalid, but each costs only one call, so M1 still covers
far more schedules than step-checked rollouts.

**Tuning effort:** 8 settings × 133,032 calls = **1,064,256 evaluator calls** (`tuning_calls` in
`validation_results.json`). For comparison, M2 greedy's validation sweep used **66,340** calls (joint
k = 1…5) and **144,315** with the fusion-only and tile-only variants. M1's tuning cost is 16× greedy's
joint sweep, yet it still ends far behind greedy: greedy k = 3 reaches 0.703 on validation at 2.55
calls/op.

## Held-out results (experiments runner, cap 8 × ops)

All 3,528 rows are valid, and no capped method went over the cap. The full runner output is
[../main/tables.md](../main/tables.md) and the raw rows are [../main/results.jsonl](../main/results.jsonl). Note that the
runner's tables use M2 as the reference. The tables below use latency ÷ **M0 default** on the same
graph (the report's Table 2 convention).

### Official (19 withheld benchmarks)

| Method | Runs | Median | IQR | Geomean | Calls/op |
|---|---|---|---|---|---|
| M0 default | 19 | 1.000 | 1.000–1.000 | 1.000 | 0.02 |
| **M1 random search** (3 seeds) | 57 | 1.000 | 0.891–1.000 | 0.926 | 8.00 |
| M2 tuned greedy (k = 3) | 19 | 0.855 | 0.722–0.939 | 0.829 | 2.41 |
| M4 transferable RL (3 seeds) | 57 | 0.874 | 0.750–0.939 | 0.839 | 0.66 |
| M5 beam | 19 | 0.908 | 0.750–0.982 | 0.835 | 0.91 |
| M5 + MatMul chains | 19 | 0.853 | 0.694–0.954 | 0.793 | 0.88 |
| M5 original, uncapped (reference) | 19 | 0.927 | 0.750–0.982 | 0.838 | 12.00 |
| **Upper bound (10 × cap)** | 19 | 0.855 | 0.701–0.939 | 0.826 | 79.22 |

Calls/op = total calls ÷ total ops. Quartiles come from Python's `statistics.quantiles(n=4)`.

### Geomean latency ÷ default per split

| Method | Seed | test | transfer | hardware | official |
|---|---|---|---|---|---|
| M1 random search | 0 | 0.876 | 0.850 | 0.921 | 0.926 |
| M1 random search | 1 | 0.869 | 0.842 | 0.922 | 0.933 |
| M1 random search | 2 | 0.873 | 0.847 | 0.928 | 0.919 |
| M1 random search | pooled | 0.873 | 0.847 | 0.924 | 0.926 |
| M2 tuned greedy | 0 | 0.767 | 0.769 | 0.706 | 0.829 |
| Upper bound (10 × cap) | 0 | 0.767 | 0.767 | 0.703 | 0.826 |

Calls/op:
- **M1:** exactly 8.00 on every split and seed, with a per-graph median of 8.00. It always spends the
  full cap.
- **Upper bound:** 79.2 (test), 79.5 (transfer), 79.2 (hardware), 79.2 (official).

For Figure 1 (transfer and official; geomean ÷ default, calls/op):

| Point | transfer | official |
|---|---|---|
| M1 seed 0 | 0.850 @ 8.00 | 0.926 @ 8.00 |
| M1 seed 1 | 0.842 @ 8.00 | 0.933 @ 8.00 |
| M1 seed 2 | 0.847 @ 8.00 | 0.919 @ 8.00 |
| Upper bound | 0.767 @ 79.5 | 0.826 @ 79.2 |

### Findings

- **M1 is the weakest search method.** It spends the full 8 calls/op and still trails greedy on every
  held-out split (official 0.926 vs 0.829). It beats default on only 25 of 57 official runs, which is
  why its official median is 1.000. It beats M2 on 2 of 57 official runs and 33 of 900 synthetic runs.
  Undirected sampling rarely finds the fusion chains that greedy builds step by step.
- **The upper bound barely moves past greedy.** At 10 × the cap (about 33× greedy's calls) it improves
  geomean by less than 0.5% on every split:
  - official: 0.826 vs 0.829
  - transfer: 0.767 vs 0.769
  - hardware: 0.703 vs 0.706
  - test: no gain, 0.767 for both

  Greedy k = 3 is therefore close to the best this move space reaches, consistent with the exhaustive
  check on ≤ 8-op graphs in `docs/results/m4/optimality_gap.txt`. Only M5 + MatMul chains (0.793 on
  official) beats it clearly, because it uses a move outside this space.

## Reproduce

```sh
uv run python -m generator --output build/synthetic        # seed 4930
uv run python scripts/tune_random.py --jobs 12             # resumes from validation_results.json
uv run --group rl python -m experiments                    # all methods in experiments/main.json
```

The runner is sequential. For these results it was split into per-(split, method, graph-chunk) configs
run in parallel on 12 cores, then the rows were merged into one `docs/results/main/results.jsonl` in the runner's order,
and the tables were re-rendered with the plain runner (it resumes, so it only re-renders). Each row
depends only on its graph, method, settings and seed, not on run order.
