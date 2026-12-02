# Fusion and tiling research for the graph scheduler

Research checked 2026-11-30. This is an implementation map for the repository's **operator grouping plus one `[w, h, k]` tile per group** problem. The cited works are related approaches, not a single direct citation chain, and none is an exact reproduction of the contest's abstract evaluator.

## Current repository state

- `evaluator/` validates complete schedules and scores them with the pinned VNRC cost model. The default traversal is raster. It supports `subgraphs`, `granularities`, and `tensors_to_retain`.
- `notebooks/rl_per_benchmark_experiment.ipynb` contains a fusion-only environment and a joint fusion–tiling environment. The latter has 11 actions: KEEP, five RETILE choices, and five FUSE-with-tile choices. It masks invalid full schedules and trains a separate REINFORCE policy on each benchmark. This is **not** cross-graph transfer.
- The notebook outputs cover benchmark IDs 1, 5, 9, 13, and 17 at 300 episodes per graph. Their final joint-policy latency divided by no-fusion baseline is 1.000, 0.961, 0.931, 0.545, and 0.986 respectively. The fusion-only policy ratios are 0.938, 1.000, 0.931, 0.545, and 0.986. These are recorded notebook results, not freshly rerun measurements; the comparison has one seed and trains and tests on the same graph.
- The older `rl_scheduler/test.ipynb` exploratory notebook was removed during repository cleanup. Its updated benchmark 17 tile comparison is preserved below; it is separate from the reproducible joint experiment.

### Benchmark 17 tile comparison from the exploratory notebook

The experiment held every subgraph and all other tiles fixed and changed only the tile for operation 0, a MatMul producing a 128 × 128 tensor. Its fast-memory capacity is 500,000 elements. The pinned `vnrc-1f19c2f-validated-v1` evaluator reported:

| Operation 0 tile `[w,h,k]` | Valid | Approximate working set | MatMul step latency | Full graph latency |
| --- | --- | ---: | ---: | ---: |
| `[256,256,256]` | No (`invalid_tiling`) | — | — | — |
| `[128,128,128]` | Yes | 49,152 | 10,000.0 | 5,081,850.9 |
| `[128,128,64]` | Yes | 32,768 | 10,015.2 | 5,081,866.1 |
| `[64,64,128]` | Yes | 20,480 | 40,000.0 | 5,111,850.9 |
| `[64,64,64]` | Yes | 12,288 | 40,000.0 | 5,111,850.9 |
| `[32,32,32]` | Yes | 3,072 | 160,000.0 | 5,231,850.9 |

The working-set estimate is `h×k + k×w + h×w` elements. Smaller tiles reduce that estimate but increased modeled latency in this local comparison. These are saved notebook outputs, not a fresh rerun or official leaderboard measurements.

## Papers and what they contribute

1. **Halide, 2012/2013 — the scheduling foundation.** Ragan-Kelley et al. make fusion, tiling, storage, and traversal explicit schedule decisions separate from the computation. This is the conceptual precedent for choosing both groups and tiles, though Halide's image pipeline execution model differs from this contest's MatMul/Pointwise DAG and single tile per fused group. [2012 paper](https://people.csail.mit.edu/jrk/halide12/) · [2013 compiler paper](https://people.csail.mit.edu/jrk/halide-pldi13.pdf)
2. **Automatically Scheduling Halide Image Processing Pipelines, 2016 — inexpensive joint heuristic.** Mullapudi et al. automatically choose locality-enhancing schedules; the later Halide paper characterizes this scheduler as greedy over one level of tiling and fusion. This is a good first non-RL baseline to adapt to the current evaluator. [Paper](https://graphics.cs.cmu.edu/projects/halidesched/mullapudi16_halidesched.pdf) · [2019 comparison](https://halide-lang.org/papers/halide_autoscheduler_2019.pdf)
3. **TVM, 2018 — deep-learning compiler context.** Chen et al. combine graph-level operator fusion and operator-level schedule optimization in one compiler stack. It is relevant background, but its graph and kernel optimization phases do not directly specify the contest's single `[w,h,k]` tile for every fused group. [Paper](https://arxiv.org/abs/1802.04799)
4. **Learning to Optimize Halide with Tree Search and Random Programs, 2019 — broader search.** Adams et al. search schedules with backtracking and coarse-to-fine refinement; their schedule space includes nested tilings and fusion at different granularities. An adapted beam/tree search over this repository's valid group-and-tile actions would test whether the current one-pass decisions are the limiting factor. Full reproduction would require Halide's richer schedule representation. [Paper](https://halide-lang.org/papers/halide_autoscheduler_2019.pdf)
5. **Apollo, 2022 — closest explicit fusion–tiling interaction.** Zhao et al. perform loop tiling in a lower layer; selected tile sizes expose fast-memory use to higher-level fusion decisions. Downstream fusion results can feed back to partitioning. A contest-scale adaptation can score each candidate fusion with its feasible tile choices, then revisit group boundaries when a tile changes. Apollo's polyhedral transformations and code generation are outside this evaluator. [Paper](https://proceedings.mlsys.org/paper_files/paper/2022/file/e175e8a86d28d935be4f43719651f86d-Paper.pdf)
6. **Welder, 2023 — tile-level data reuse.** Shi et al. use a tile-graph and tile traffic cost model to trade off reuse within and between operators, choosing tile sizes and fusion/memory placement together. This is the most relevant ambitious target for the contest's data-movement objective. A faithful Welder reproduction needs tile-level dependency propagation and multiple memory layers; the current evaluator can only support an adapted search over group tiles and modeled latency. [Paper](https://www.usenix.org/conference/osdi23/presentation/shi) · [PDF](https://www.usenix.org/system/files/osdi23-shi.pdf)

### Related learning work, not an exact joint fusion–tiling paper

**Transferable Graph Optimizers for ML Compilers (GO), 2020** learns graph-level decisions with an inductive graph neural network and recurrent attention. Its evaluated tasks include operation fusion, placement, and scheduling; the paper discusses tiling as a compiler problem but does not evaluate a joint fusion-plus-`[w,h,k]` tile policy. It is the right reference if the next question is **how to transfer a policy across unseen graphs**, after establishing stronger search baselines. [Paper](https://proceedings.neurips.cc/paper_files/paper/2020/file/9f29450d2eb58feb555078bdefe28aa5-Paper.pdf)

## Suggested implementation sequence in this repository

1. **Lock a fair comparison.** Move the environment and runners from the notebook into importable code, preserve the notebook's current results, and evaluate the same benchmark split, seed set, evaluator configuration, and search budget for every method. Report final-policy and best-found schedules separately. Add held-out graphs before claiming transfer.
2. **2016 Halide-inspired heuristic.** At every eligible boundary, evaluate KEEP, RETILE, and each feasible FUSE-with-tile choice. Pick the action with the lowest complete-schedule latency, and repeat passes until no improvement. This extends the existing fusion-only greedy comparator and is directly implementable with `Evaluator.evaluate()`.
3. **2019 Halide-inspired tree/beam search.** Keep several valid partial schedules at each decision depth and allow backtracking. Use evaluator calls as the budget, and compare against the heuristic at identical budgets. This isolates the value of search from learning.
4. **Apollo-inspired tile-aware fusion.** Rank a proposed merge only after checking its feasible tiles and full-schedule latency; allow a changed tile to reopen nearby merge decisions. Record where a merge fails memory or tiling validation. This is the closest paper-inspired extension of the current environment.
5. **Welder-inspired traffic-guided search.** Estimate tile-level boundary traffic and memory footprint from graph shapes, use the estimate to prioritize candidate `(group, tile)` pairs, then score finalists with the authoritative evaluator. Keep this clearly labeled as an adaptation, not Welder itself.
6. **GO-inspired transfer policy, if the project scope expands to generalization.** Add graph edges, tensor shapes, op costs, hardware features, and action/validity features to the observation. Train on some graphs and test on unseen graphs. Compare with the non-learning methods above.

The first four items remain within fusion and tiling. The fifth adds a search heuristic but still optimizes only fusion and tiles. The sixth changes the learner, not the schedule decisions. Avoid presenting any adapted result as a reproduction of a paper's reported hardware speedups: the papers use real CPU/GPU/accelerator executions, while this project scores an abstract roofline-style model.
