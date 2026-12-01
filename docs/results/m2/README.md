# M2 · Bounded joint greedy: results (2026-12-01)

Recorded for the final report (#15, #7, #17). Same conventions as `docs/results/m4`: modeled latencies from the pinned project evaluator (`vnrc-1f19c2f-validated-v1`), ratios are geometric means of `latency / baseline` (lower is better), calls are counted by the shared counter (`scheduling/counter.py`: repeats free, invalid counted, cap = 8 × ops), divided by total ops. Dataset: generator seed 4930 (100 validation / 100 transfer) and the 19 official benchmarks not used to train M4.

## Method

`scheduling/greedy.py: greedy(problem, counter, shortlist=k, allowed=None)`. One left-to-right pass over the groups with the shared moves (`scheduling/actions.py`). At each position it scores KEEP (free), RETILE(t) and, if the merge passes the structural check, FUSE(t) for the `k` shortlisted tiles, and keeps the best valid move (ties go to FUSE, then RETILE, then KEEP). FUSE keeps the cursor on the merged group, so runs of groups fuse one at a time. If the cap is reached mid-pass it stops and returns the best valid schedule so far.

- **Tuning knob:** `shortlist` k = catalog tiles tried per move kind (1–5). Tiles are ranked by how often each has won earlier in this pass, ties in catalog order. k = 5 tries every tile and reproduces the one-pass reference (`rl_scheduler/train.py: greedy_reference`) exactly: 0.737x and 4.39 calls/op on validation.
- **Gain attribution:** `allowed={"keep","fuse"}` (fusion-only) and `allowed={"keep","retile"}` (tile-only), same cap and same k.
- Every returned schedule is checked against the fixed rules (`check_rules`). Tests: `tests/test_greedy.py` (cap stops the search at every cap below a full pass, the result is the best valid schedule, the shortlist reduces calls, the variants never use the excluded moves).

Reproduce:

```bash
uv run python scripts/run_greedy.py --split validation --shortlist 1 2 3 4 5
uv run python scripts/run_greedy.py --split transfer --shortlist 3 5
uv run python scripts/run_greedy.py --split official --shortlist 3 5
# M4's budget (cap = 1 x ops)
uv run python scripts/run_greedy.py --split validation --shortlist 1 2 3 4 5 --variants joint --cap-per-op 1 --out docs/results/m2/validation_results_cap1.json
uv run python scripts/run_greedy.py --split transfer --shortlist 2 --variants joint --cap-per-op 1 --out docs/results/m2/transfer_results_cap1.json
uv run python scripts/run_greedy.py --split official --shortlist 2 --variants joint --cap-per-op 1 --out docs/results/m2/official_results_cap1.json
```

## 1. Validation sweep (picks k), cap = 8 × ops

| k | Joint | calls/op | Fusion-only | calls/op | Tile-only | calls/op |
|---|---|---|---|---|---|---|
| 1 | 0.873x | 0.72 | 0.873x | 0.45 | 1.000x | 0.27 |
| 2 | 0.706x | 1.55 | 0.852x | 0.88 | 0.823x | 0.79 |
| **3** | **0.703x** | **2.55** | 0.849x | 1.33 | 0.823x | 1.64 |
| 4 | 0.739x | 3.27 | 0.792x | 1.77 | 0.823x | 2.16 |
| 5 (full pass) | 0.737x | 4.39 | 0.790x | 2.22 | 0.823x | 3.16 |

Every run finished its pass on all 100 graphs before the cap. **Chosen k = 3** (lowest validation latency; this is the value Giang can retune in #7). k = 2 is nearly as good at 60% of the calls.

Trying fewer tiles beats trying all of them (0.703x vs 0.737x). With every tile available, greedy often takes the tile that is best for the group right now and then can't fuse the next group under it. With k = 1, only the native tile is tried, so tile-only gains nothing (native = baseline tile).

## 2. Transfer (100 graphs, held-out families), run once

| Method | Latency | Worst | Calls/op | attention | pointwise_dag | Time/graph |
|---|---|---|---|---|---|---|
| **M2 joint, k = 3** | **0.759x** | 1.000 | 1.98 | 0.803 | 0.717 | 96 ms |
| M2 fusion-only, k = 3 | 0.799x | 1.000 | 1.01 | 0.891 | 0.717 | 44 ms |
| M2 tile-only, k = 3 | 0.949x | 1.000 | 1.33 | 0.900 | 1.000 | 77 ms |
| M2 joint, k = 5 (full pass) | 0.756x | 1.000 | 3.51 | 0.803 | 0.711 | 167 ms |
| M2 fusion-only, k = 5 | 0.788x | 1.000 | 1.60 | 0.874 | 0.711 | 71 ms |
| M2 tile-only, k = 5 | 0.949x | 1.000 | 2.63 | 0.900 | 1.000 | 137 ms |
| M2 joint, k = 2, **cap = 1 × ops** | 0.812x | 1.000 | 0.83 | 0.884 | 0.745 | 48 ms |
| M4 seeds 0/1/2 (from `../m4`) | 0.776 / 0.778 / 0.780x | 1.12–1.16 | 0.53–0.67 | 0.809 (s0) | 0.745 (s0) | 27–31 ms |

Per graph vs M4 (k = 3): M2 is better on 20/30/27 graphs, ties on 77/68/71, and is worse on 3/2/2 (seeds 0/1/2). M2 never ends slower than the baseline.

## 3. Official benchmarks not used in training (19 graphs), run once

| Method | Latency | Worst | Calls/op | Time/graph |
|---|---|---|---|---|
| **M2 joint, k = 3** | **0.829x** | 0.987 | 2.41 | 137 ms |
| M2 fusion-only, k = 3 | 0.885x | 1.000 | 1.47 | 74 ms |
| M2 tile-only, k = 3 | 0.932x | 1.000 | 1.50 | 110 ms |
| M2 joint, k = 5 (full pass) | 0.828x | 0.987 | 4.28 | 230 ms |
| M2 fusion-only, k = 5 | 0.839x | 0.987 | 2.45 | 113 ms |
| M2 tile-only, k = 5 | 0.932x | 1.000 | 2.99 | 189 ms |
| M2 joint, k = 2, **cap = 1 × ops** | 0.897x | 0.987 | 0.95 | 63 ms |
| M4 seeds 0/1/2 (from `../m4`) | 0.875 / 0.874 / 0.869x | 1.069 | 0.51–0.75 | 27–35 ms |

Per graph vs M4 (k = 3): M2 is better on 6/7/9 graphs and ties on the rest. M4 never beats M2 on an official graph. All 19 passes finished before the cap.

## 4. Gain attribution (for §6)

- **Fusion carries most of the gain; tiling adds on top.** Transfer at k = 3: joint 0.759x, fusion-only 0.799x, tile-only 0.949x. Official: 0.829x, 0.885x, 0.932x. Same picture as the M4 ablation (`../m4`, section 2).
- On pointwise_dag, tile-only is exactly 1.000x for both M2 and M4, so all of the gain there comes from fusion.
- Fusion-only and tile-only don't add up to joint: each is worse alone than together, so the two interact (a tile change can enable or block a fusion).

## 5. Same budget as M4?

M4 spends ~0.6 calls/op. At the shared cap (8 × ops), M2 uses 2–2.5 calls/op and beats M4 (transfer 0.759x vs 0.776–0.780x; official 0.829x vs 0.869–0.875x). At M4's budget (cap = 1 × ops, best k = 2 on validation), greedy runs out of calls partway through most graphs (finished 19/100 on validation, 41/100 on transfer, 4/19 official) and falls behind M4: validation 0.832x vs 0.715–0.723x, transfer 0.812x vs 0.776–0.780x, official 0.897x vs 0.869–0.875x. So M4's advantage is call efficiency, not final quality.

## 6. Cap-exhaustion check (sample for Phuc)

`sample_trace_benchmark6.json`: benchmark 6 (17 ops, 4 tensors read by more than one op), k = 3, with the schedule and a per-step trace (position, move, tile, moves tried, latency, cumulative calls).

| Cap | Calls used | Finished pass | Latency | Evaluator time |
|---|---|---|---|---|
| 8 × ops = 136 | 46 | yes | 0.694x | 4.2 ms |
| 2 × ops = 34 | 34 | no (stopped after deciding 10 of 14 groups) | 0.792x | 2.9 ms |

With the smaller cap the counter stops the search at exactly 34 calls and greedy returns the best valid schedule found so far.

## Files

- `validation_results.json`, `transfer_results.json`, `official_results.json`: cap 8 × ops, per-graph rows (ratio, latency, calls, invalid, exhausted, finished, groups, time).
- `*_results_cap1.json`: cap 1 × ops.
- `sample_trace_benchmark6.json`: trace and schedules for the cap check.
