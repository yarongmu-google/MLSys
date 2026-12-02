# M5 · Track A winner's beam search under our rules: results (2026-12-01)

For #24. Same conventions as `docs/results/m2` and `docs/results/m4`: modeled latency from the pinned project evaluator (`vnrc-1f19c2f-validated-v1`), ratio = geometric mean of `latency / baseline` (lower is better), calls counted by the shared counter (`scheduling/counter.py`: repeats free, invalid calls counted), cap = 8 × ops unless stated. Code: `nam/transferable-rl-policy` at `659909e` (which includes `main`) plus M5. Dataset: generator seed 4930 as on `main` (800 / 100 / 100 / 100 / 100). M2 is Nam's `greedy` with shortlist 3, as registered in `experiments/main.json`.

## 1. Their method and the settings they used

Team Vinci (Wenqi Deng) won Track A with 19.22: [code at dde1a9f](https://github.com/wenqi-deng/mlsys-2026-graph-scheduler/tree/dde1a9f), Apache 2.0. It is a beam search over partial schedules (`source/state_search.cpp`). A state is the set of covered ops, the tensors in slow memory and the tensors kept in fast memory by the previous subgraph.

- **Candidates** (`candidate_generator.cpp`): each ready op alone, linear chains of pointwise ops, pointwise backward cones, and the same cones with covered producers recomputed. **MatMuls are never fused** (their MatMul + pointwise chain is commented out). Candidates are sorted larger first, then without recompute, and cut to a limit per state. A candidate must consume every tensor the previous subgraph kept resident.
- **Tile and retain choice** (`cost_model.cpp`, `retention_policy.cpp`): (w, h) halve from min(dim, native) down to 1 and are tried by area, largest first; a MatMul takes the largest k that fits. Within the first area that fits, the fastest tile wins. For each tile the empty retain set and up to 6 outputs (pairs too) ranked by future reuse are tried. MatMul subgraphs use a row-snake order.
- **Beam** (`state_search.cpp`): states reaching the same (covered, stored, resident) keep the faster one; the beam keeps the states with the lowest latency + 0.1 × base cost of the uncovered ops; the search ends at the first step where a state covers every op with every graph output in slow memory.

| Setting (`search_types.h`, `solver.cpp`) | ≤ 50 ops | 51–80 ops | > 80 ops |
|---|---|---|---|
| Beam width | 8 | 4 | 5 |
| Candidates per state | 48 | 48 | 48 |
| Ops per cone | 6 | 5 | 5 |
| Chain length | 16 | 16 | 16 |
| Recompute depth | 2 | 2 | 1 |
| Retained outputs | 2 | 2 | 1 |
| Search steps | 512 | 512 | 512 |

## 2. The port and what our evaluator accepts

`scheduling/beam.py: beam_search(problem, counter, beam_width=, candidate_limit=)`, registered as `beam` in `experiments/methods.py`. Every tile/retain choice is a full schedule scored through the shared counter: the state's subgraphs, the candidate, then a fixed valid completion (each remaining op alone at its baseline tile). The candidate's latency is its entry in `subgraph_latencies`. Infeasible choices count as calls. There is no internal simulator.

| Their feature | Our evaluator | In M5 |
|---|---|---|
| Groups that are not adjacent in topological order | accepted | kept |
| Retained tensors (`tensors_to_retain`) | accepted for the next subgraph only, as in theirs | kept |
| Recomputation (an op in two subgraphs) | accepted | kept |
| Snake traversal | only with `allow_snake=True`; the runner checks raster only | **dropped** (raster) |
| Writing a tensor that is also consumed inside its subgraph | **rejected**: it stays ephemeral (contest Example 3) | cones that would need it are not candidates |

`tests/test_beam.py` checks each row, including the contest's Example 3 numbers (spilling 11,468.8, recompute 6,276.8, retain 4,638.4). Because of the last row, every M5 candidate has one boundary output, so retain sets hold at most one tensor. Two more changes only matter with a small candidate limit: the resident check runs before the limit (theirs runs after), and if no candidate within the limit can be placed the search keeps going down the list (theirs throws). All five changes are listed at the top of `scheduling/beam.py`.

M5's action space differs from the shared KEEP / RETILE / FUSE (#6) both ways: it adds non-adjacent groups, retention and recomputation, but it never fuses a MatMul with anything.

## 3. Sanity check without a cap (released benchmarks)

`python3 scripts/run_beam.py sanity` (`sanity.json`). "port + their rules" runs the same Python search with their simulator (through `scripts/vinci_sim.cpp`), their output rule, snake order and their candidate-limit order, to test the search logic alone. Their C++ breaks exact ties in the beam by hash-map order, which Python cannot copy, so it is also run with 20 random tie orders.

| Bench | Ops | Binary, own simulator | Binary under our evaluator | Port + their rules vs binary | 20 tie orders: gap range | Orders with binary's latency | M5 uncapped (ours) | M2 tuned greedy, cap 8 |
|---|---|---|---|---|---|---|---|---|
| 1 | 5 | 471,501 | 1.000x | identical | 0 | 20/20 | 1.000x | 0.875x |
| 5 | 19 | 961,195 | 0.719x | −3.64% | −3.64% to 0 | 12/20 (3 identical groups) | 0.693x | 0.745x |
| 9 | 32 | 167,530,988 | 1.000x | identical | 0 | 20/20 | 1.000x | 0.931x |
| 13 | 63 | 166,408,847 | 1.000x | +0.003% | −0.0016% to −0.0004% | 0/20 | 0.750x | 0.546x |
| 17 | 103 | 46,386,493 | 0.989x | 0.000% | −0.034% to +0.011% | 3/20 | 0.987x | 0.986x |

- **The search logic is faithful.** With their simulator the port rebuilds their binary exactly on 1 and 9, matches its latency in most tie orders on 5, and stays within 0.04% on 13 and 17. The rest is tie order.
- **The two cost models disagree.** Their simulator's totals are 1.1× (bench 1) to 7.5× (bench 13) our evaluator's for the same schedules, so their own numbers cannot be compared with ours. All M5 numbers below are under our evaluator.
- **Under our evaluator the winner's method is weak here.** On 1 and 9 neither the port nor their binary beats the baseline: their candidate rules find no pointwise chain or cone there (bench 1 has no pointwise-to-pointwise edge at all), and for a single op the largest tile that fits is our baseline tile. M2 wins on 1, 9 and 13 because it fuses MatMuls. M5 wins on 5 (pointwise cones). Snake order made no difference on these graphs.
- Our output rule (change 2) removed no cone on these five graphs. Neither the binary nor the port chose recomputation; both retain tensors on 13 and 17 (binary 6 and 15, port 31 and 17).
- Uncapped M5 needs up to 114 calls per op (bench 17: 11,751 calls, 27 s).

## 4. Same budget: tuning on validation + released (cap = 8 × ops)

`python3 scripts/run_beam.py tune --jobs 8` (`tuning.json`): beam width {1, 2, 3, 4} × candidate limit {1, 2, 3, 4, 6, 8} and the original settings, on 100 validation graphs and the 5 released benchmarks. **Tuning spent 386,954 evaluator calls.** No run got stuck.

| Setting (beam × limit) | All 105 | Validation | Released | Calls/op | Finished before cap |
|---|---|---|---|---|---|
| **1 × 1 (chosen)** | **0.8295x** | **0.8271x** | **0.8781x** | **0.88** | **100%** |
| 1 × 2 | 0.8332x | 0.8307x | 0.8847x | 1.24 | 99% |
| 1 × 4 | 0.8361x | 0.8339x | 0.8815x | 1.84 | 97% |
| 1 × 8 | 0.8371x | 0.8349x | 0.8815x | 2.48 | 96% |
| 2 × 2 | 0.8402x | 0.8377x | 0.8908x | 1.92 | 96% |
| 2 × 4 | 0.8474x | 0.8440x | 0.9186x | 2.93 | 91% |
| 3 × 3 | 0.8509x | 0.8477x | 0.9191x | 3.27 | 90% |
| 4 × 4 | 0.8579x | 0.8533x | 0.9549x | 4.26 | 77% |
| 4 × 8 | 0.8652x | 0.8601x | 0.9725x | 4.45 | 69% |
| Original (size-dependent) | 0.8697x | 0.8644x | 0.9817x | 4.53 | 63% |
| *M2 tuned greedy (k = 3), same graphs* | *0.7661x* | *0.7645x* | *0.7994x* | *2.41* | — |

With a limit of 1 the beam width makes no difference (1–4 × 1 give identical results). **Chosen: beam 1 × limit 1** (lowest ratio, then fewest calls). Every wider setting is worse even when it finishes: their ranking (latency so far + 0.1 × remaining base cost) was tuned for their cost model and, under ours, steers the beam away from the large fusions. At the original settings 37% of graphs run out of budget. M5 frozen is in effect "always take the largest legal subgraph, then their tile and retain search".

## 5. Held-out run (once, frozen)

`python3 -m experiments --config docs/results/m5/config.json --output docs/results/m5/heldout`: rows in the runner's schema in `heldout/results.jsonl` (976 rows, all valid; method names as in `experiments/main.json`, so they merge into the main table), the runner's tables (medians) in `heldout/tables.md`. On the 19 withheld benchmarks M2 gives 0.829x, the same as `docs/results/m2`. Geometric means:

| Split | Graphs | M2 tuned greedy (k = 3) | calls/op | **M5 frozen (1 × 1)** | calls/op | M5 original, uncapped (reference) | calls/op |
|---|---|---|---|---|---|---|---|
| official (19 withheld) | 19 | 0.829x | 2.41 | **0.835x** | 0.91 | 0.838x | 12.0 (6 graphs over the cap) |
| test (seen families) | 100 | 0.768x | 2.32 | **0.851x** | 0.81 | — | — |
| transfer (new families) | 100 | 0.769x | 1.94 | **0.752x** | 0.70 | — | — |
| hardware (pressure > 10) | 100 | 0.706x | 2.59 | **0.765x** | 1.00 | — | — |

M4 on the same 19 withheld benchmarks (`docs/results/m4` section 9, M4-merge with the safety rule, as registered in `main.json`): 0.836 / 0.841 / 0.839x for seeds 0 / 1 / 2 at 0.60–0.78 calls per op. Nam's M4 numbers on the synthetic splits come from an earlier generator version, so they are not comparable with the rows above; running `experiments/main.json` gives all methods on the same graphs.

Per graph, M5 beats M2 on 6 / 29 / 33 / 14 graphs and loses on 12 / 67 / 63 / 72 (official / test / transfer / hardware); the rest tie.

- **The cap costs M5 nothing.** Uncapped, the original settings use 12 calls per op and end slightly worse on the withheld benchmarks (0.838x vs 0.835x) than the frozen setting at under 1 call per op.
- **M5 trails M2 except on new families.** On `transfer` the geometric mean favors M5 (0.752x vs 0.769x) because its pointwise cones and retention give large gains on some `pointwise_dag` graphs, though M2 still wins on more graphs (median 0.864 vs 0.943). Elsewhere M2's MatMul fusion wins.
- **M5 is cheap.** It uses 0.7–1.0 calls per op, close to M4's frozen pass, against 1.9–2.6 for M2. On the 19 withheld benchmarks it ties M4 (0.835x vs 0.836–0.841x) at a similar budget.
- Our evaluator's latencies differ from the cost model the contest was won on (section 3), so this is not a claim about how the winning entry scores in the contest.

## 6. M5 + MatMul chains (our extension, 2026-12-02)

Why M5 trails M2: on the tuning graphs M2 drops from 0.766x to 0.909x without fusion, and it forms 1,202 fused groups that contain a MatMul, a kind of group M5 never makes. The winner's code never fuses a MatMul (their MatMul + pointwise chain is commented out in `candidate_generator.cpp`, although their report lists it). Turning it back on with their mixed-candidate tile search (every (w, h) and k) spends the budget: 0.912x, cut by the cap on 86 of 105 tuning graphs.

`matmul_chains=True` (`scheduling/beam.py`, off by default) turns the chain back on and gives it the tile search they use for a single MatMul: (w, h) by area, largest first, the largest k that fits, the fastest choice within the first area that fits. Registered as **M5 + MatMul chains** in `experiments/main.json`. This is not the winner's submission; `M5 beam` stays the faithful port.

**Tuning** (`python3 scripts/run_beam.py tune --jobs 8 --matmul-chains`, `tuning-matmul-chains.json`, same grid, graphs and cap as section 4, 487,261 calls): beam 1 × 1 is again best, **0.7999x** at 0.99 calls per op, finishing on 99% of graphs (M5 1 × 1: 0.8295x; M2: 0.7661x). Wider settings are worse, as in section 4; the original settings give 0.8654x and are cut by the cap on 49% of graphs.

**Held-out, run once** (same command as section 5; the runner kept the existing rows and added 319, all valid, none over the cap). Geometric mean ratio to M0, calls per op in parentheses:

| Split | M2 tuned greedy | M5 beam | **M5 + MatMul chains** | vs M2 per graph: wins / losses, median |
|---|---|---|---|---|
| official (19 withheld) | 0.829x (2.41) | 0.835x (0.91) | **0.793x** (0.88) | 6 / 11, 1.011 |
| test | **0.767x** (2.32) | 0.851x (0.81) | 0.804x (0.87) | 41 / 51, 1.005 |
| transfer | 0.769x (1.94) | 0.752x (0.70) | **0.719x** (0.73) | 49 / 47, 1.000 |
| hardware | **0.706x** (2.59) | 0.765x (1.00) | 0.770x (1.49) | 23 / 71, 1.071 |

By family (test + transfer + hardware, geometric mean): M5 + MatMul chains beats M2 on attention (0.788 vs 0.839), pointwise_dag (0.656 vs 0.704) and mixed (0.782 vs 0.785), and trails on fanout (0.763 vs 0.751), residual_mlp (0.740 vs 0.710) and gated_mlp (0.868 vs 0.702).

- **On the 19 withheld benchmarks it is the best method so far** by geometric mean (0.793x vs M2 0.829x and M4 0.836–0.841x), at about a third of M2's calls. M2 still wins on more of those graphs (11 vs 6): the mean comes from a few large wins.
- **Gated MLP is the remaining gap.** About 30% of M2's MatMul fusions put two or three MatMuls in one group (351 of 1,202 on the tuning graphs); a MatMul + pointwise chain cannot, so M5 + MatMul chains is no better than M5 there.
- **Hardware split:** under tight memory the chains help little and M2 keeps a clear lead.

## Reproduce

```bash
python3 scripts/setup_vnrc.py --backend-only           # our evaluator
python3 -m generator --output build/synthetic          # the frozen dataset
python3 scripts/setup_vinci.py                         # their binary + simulator bridge (sanity only)
python3 scripts/run_beam.py sanity                     # section 3
python3 scripts/run_beam.py tune --jobs 8              # section 4
python3 scripts/run_beam.py tune --jobs 8 --matmul-chains   # section 6
python3 -m experiments --config docs/results/m5/config.json --output docs/results/m5/heldout   # section 5
```
