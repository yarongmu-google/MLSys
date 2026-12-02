# M4 · Transferable REINFORCE: results (2026-12-01)

Recorded for the final report (#6, #17, #19). All latencies are **modeled** latencies from the pinned project evaluator (`vnrc-1f19c2f-validated-v1`). They are not official contest scores. Ratios are geometric means of `latency / baseline` (lower is better; 1.0 is the evaluator's singleton baseline). Calls are evaluator calls counted by the shared counter (`scheduling/counter.py`: repeats free, invalid counted, cap = 8 × ops), divided by total ops.

Code at commit `bad89ea` on `nam/transferable-rl-policy` (PR #23). Python 3.12.13, torch 2.15.0, dataset = generator seed 4930 (800 train / 100 validation / 100 transfer).

## Setup

| | |
|---|---|
| Moves | Shared `scheduling` actions: KEEP, RETILE ×5, FUSE ×5 (11), structurally illegal moves masked |
| Tile catalog | `(1,1,1) (1,1,¼) (½,1,1) (½,1,¼) (1,¼,¼)` × native, resolved per group |
| Rules | Topological order, raster traversal, empty retention, catalog-or-baseline tiles |
| Features | 21 local numbers: current group (9), next group (9), hardware (2), progress (1) |
| Model | Actor MLP 21→64→64→11 (tanh, ~6.3k weights) + critic MLP 21→64→1 (~1.5k weights, training only) |
| Algorithm | REINFORCE with learned value baseline (Monte-Carlo actor-critic). Step reward log(old/new latency), 0 for a rejected move |
| Optimizer | Adam lr 3e-3, batch 16 graphs, entropy 0.01, critic weight 0.5, 20 epochs |
| Training data | 800 synthetic train graphs + official benchmarks 1, 5, 9, 13, 17 |
| Checkpoint selection | Best epoch on 100 validation graphs (frozen, argmax) |
| Inference | Frozen argmax, one scored move per decision, fallback to KEEP if rejected |

Reproduce:

```bash
uv run python -m generator --output build/synthetic
uv run --group rl python -m rl_scheduler train --preset m4-merge --seed 0   # also seeds 1, 2; see rl_scheduler/README.md
uv run --group rl python -m rl_scheduler.evaluate --runs m4-pen0-seed0 m4-pen0-seed1 m4-pen0-seed2
uv run --group rl python -m rl_scheduler.evaluate --split official --runs m4-pen0-seed0 m4-pen0-seed1 m4-pen0-seed2
```

The checkpoints are in `runs/m4-pen0-seed*/checkpoint.pt`. Copy one to `build/rl/<name>/` to evaluate without retraining.

## 1. Validation (familiar families, picked the checkpoint, so slightly optimistic)

| Method | Latency | Calls/op |
|---|---|---|
| Greedy, one full pass (reference) | 0.737x | 4.39 |
| M4 seed 0 (best epoch 17) | 0.723x | 0.52 |
| M4 seed 1 (best epoch 20) | 0.723x | 0.63 |
| M4 seed 2 (best epoch 6) | 0.715x | 0.72 |
| **M4 mean of 3 seeds** | **0.720x** (spread 0.008) | ~0.62 |

## 2. Transfer split (100 graphs, held-out families: attention, pointwise_dag), run once

| Method | Latency | Worst graph | Calls/op | Time/graph |
|---|---|---|---|---|
| Greedy, one full pass | **0.756x** | — | 3.51 | — |
| M4 seed 0 | 0.776x | 1.121 | 0.53 | 27 ms |
| M4 seed 1 | 0.778x | 1.157 | 0.60 | 29 ms |
| M4 seed 2 | 0.780x | 1.158 | 0.67 | 31 ms |

By family (seed 0): attention 0.809x (greedy 0.803x), pointwise_dag 0.745x (greedy 0.711x).
On 1–3 of the 100 graphs (depending on the seed), the frozen policy ends slower than the baseline (worst: transfer/00074, 16 ops, 1.12–1.16x).

### Action-space ablation (same frozen checkpoints, no retraining)

| Allowed moves | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| All | 0.776x | 0.778x | 0.780x |
| Fuse-only (KEEP + FUSE) | 0.815x | 0.815x | 0.835x |
| Tile-only (KEEP + RETILE) | 0.950x | 0.953x | 0.953x |

Fusion carries most of the gain. Tiling alone gives ~5%, and adds ~4–6% on top of fusion. On pointwise_dag, tile-only is exactly 1.000x.

## 3. Official benchmarks not used in training (19 graphs: 2–4, 6–8, 10–12, 14–16, 18–24), run once

| Method | Latency | Worst graph | Calls/op |
|---|---|---|---|
| Greedy, one full pass | **0.828x** | — | 4.28 |
| M4 seed 0 | 0.875x | 1.069 | 0.51 |
| M4 seed 1 | 0.874x | 1.069 | 0.52 |
| M4 seed 2 | 0.869x | 1.069 | 0.75 |
| Fuse-only (3 seeds) | 0.921–0.925x | | |
| Tile-only (3 seeds) | 0.932–0.937x | | |

Per graph (seed 0): it ties greedy exactly on 12 of 19 and is within 0.02 on benchmark 8. It is slightly behind on 7 (0.857 vs 0.786) and 10 (0.852 vs 0.823). It clearly misses on 4 (1.000 vs 0.818), 6 (1.000 vs 0.694), 14 (1.062 vs 0.855) and 23 (1.069 vs 0.939).

**Disclosure:** these graphs are not fully unseen. The generator's cost and hardware ranges were derived from all 24 official graphs (#17).

## 4. Offline training cost (for the break-even table)

| Seed | Evaluator calls | Wall time |
|---|---|---|
| 0 | 520,190 | 584 s |
| 1 | 604,303 | 824 s |
| 2 | 563,773 | 616 s |

On a laptop CPU, single thread. Two runs trained in parallel, so the wall times are approximate. Validation passes are not included in the call counts.

## 5. Inference cost (seed 0, frozen, transfer + 19 official graphs)

| | |
|---|---|
| Time per graph | 27–35 ms (transfer), 27–35 ms (official), single CPU thread |
| Model | actor 6,283 parameters = 24.5 KB (float32); checkpoint file 34.4 KB including the critic |
| Peak Python memory per graph | median 107 KB, max 976 KB; the largest graph (152 ops) used 763 KB |
| Whole process | 227 MB peak RSS before any episode (Python + torch + evaluator backends for 119 graphs); +7 MB after all 119 frozen episodes |

The per-graph peak is measured with `tracemalloc` (schedule copies, features, counter cache). It excludes the native evaluator and torch's C allocations, which are negligible for a 21→64→64→11 MLP. Reproduce with `uv run --group rl python -m rl_scheduler.measure_memory --run m4-pen0-seed0`. Raw numbers are in `inference_memory.json`.

## 6. Training history (what we tried)

| Run | Change | Best validation | Note |
|---|---|---|---|
| `m4-seed0` | plain REINFORCE, batch-normalized returns, −0.1 for rejected moves | 0.875x | 5 epochs stuck on "always KEEP" |
| `m4-critic-seed0` | + learned critic | 0.728x | |
| `m4-critic-lr1e-3-seed0` | critic, lr 1e-3 | 1.000x | never left "always KEEP" |
| `m4-critic-seed1` | critic, seed 1 | 1.000x | collapsed to "always KEEP" |
| `m4-critic-seed2` | critic, seed 2 | 0.812x | plateaued (run stopped at epoch 18) |
| `m4-seed1-ent05` | critic, seed 1, entropy 0.05 | 0.734x | exploration fixes collapse |
| **`m4-pen0-seed{0,1,2}`** | critic, **no penalty for rejected moves** | 0.723 / 0.723 / 0.715x | **final setting**, stable across seeds |

Logs are in `runs/*.log`.

## 7. M4-GO: adding a GO-style graph encoder (2026-12-01)

Ideas from "Transferable Graph Optimizers for ML Compilers" (Zhou et al., NeurIPS 2020; `docs/references/`). Every op gets an embedding from **2 GraphSAGE layers** (own features + mean of predecessors + mean of successors, residual) followed by **1 Transformer encoder layer** over all ops in topological order (64-d, 4 heads). The encoder runs once per graph. Each decision reads layer-normed [current-group embedding, next-group embedding, graph mean] plus M4's 21 local features → MLP 213→128→64→11. Everything else is the same as M4: moves, counter, cap, REINFORCE + critic trainer, no penalty for rejected moves, 20 epochs. So the only change is graph context. Not adopted from GO: PPO, and deciding all nodes at once with iterative refinement. Code: `rl_scheduler/go_policy.py`, `--model go`.

| | M4 (local MLP) | M4-GO |
|---|---|---|
| Actor parameters | 6,283 | 95,691 (109,452 with critic) |
| Checkpoint | 34 KB | 438 KB |
| Training (per seed) | 520–604k calls, 10–14 min | 541–562k calls, ~12 min |
| Settings | lr 3e-3 | lr 3e-4, grad-norm clip 1.0 |

**v1 (lr 3e-3, no layer-norm, no clipping) failed:** all 3 seeds collapsed to one fixed move ("fuse with tile (1,1,¼)", else "retile (1,1,¼)"). The node embeddings were almost identical across ops (std across nodes 0.06 vs magnitude 0.74). v2 adds layer-norm on the graph context, gradient clipping and lr 3e-4. With lr 1e-3, v2 fell back to the fixed-move mode for 8 of 20 epochs (logs in `runs/`).

| Split | Metric | M4 seeds 0/1/2 | M4-GO seeds 0/1/2 | Greedy |
|---|---|---|---|---|
| Validation (picked checkpoint) | latency | 0.723 / 0.723 / 0.715x | 0.722 / 0.716 / 0.721x | 0.737x |
| | calls/op | 0.52 / 0.63 / 0.72 | 0.61 / 0.66 / 0.59 | 4.39 |
| Transfer (run once) | latency | 0.776 / 0.778 / 0.780x | 0.778 / 0.798 / 0.777x | 0.756x |
| | worst graph | 1.12 / 1.16 / 1.16 | 1.16 / 1.21 / 1.04 | |
| Official 19 (run once) | latency | 0.875 / 0.874 / 0.869x | 0.869 / 0.870 / 0.872x | 0.828x |
| Transfer ablation | fuse-only | 0.815 / 0.815 / 0.835x | 0.815 / 0.835 / 0.799x | |
| | tile-only | 0.950 / 0.953 / 0.953x | 0.952 / 0.962 / 0.950x | |

The official graphs M4 missed (latency vs baseline, seeds 0/1/2):

| Benchmark | Greedy | M4 | M4-GO |
|---|---|---|---|
| 4 | 0.818 | 1.000 / 1.000 / 0.879 | 1.000 / 0.879 / 1.000 |
| 6 | 0.694 | 1.000 / 0.972 / 0.778 | 0.917 / 0.833 / 0.972 |
| 14 | 0.855 | 1.062 / 1.062 / 1.062 | 1.062 / 1.092 / 1.062 |
| 23 | 0.939 | 1.069 / 1.069 / 1.069 | 1.069 / 1.084 / 1.069 |

**Conclusion:** at this scale, the GO-style encoder does **not** improve on the local-feature M4. It ties on validation and on the official graphs, is equal or slightly worse on transfer (one seed 0.798x), and costs 15× more parameters. Benchmark 6 improves for some seeds but not consistently. Benchmarks 14 and 23 fail the same way for both models: the frozen policy accepts a move that makes the schedule slower. That points to the inference rule (e.g. `topk=1`, keep a move only if it doesn't hurt) rather than to missing graph context. Raw results: `transfer_results_m4go.json`, `official_results_m4go.json`; runs in `runs/m4go-*`.

## 8. M4-merge: fixing the root causes of the failures (2026-12-01)

Tracing the frozen M4 policy showed two failure mechanisms:
- **Benchmark 6:** the full-tile fuse runs out of memory at every position. The policy falls back to KEEP and never tries a smaller tile.
- **Benchmark 14:** the policy keeps a fuse that makes the schedule 22% slower, and there is no undo.

More data is not the cure. In 100 train graphs, "full-tile fuse is out of memory but a smaller tile fits" occurs at 26% of all fuse points (24/100 graphs). The causes were (1) a rejected move cost nothing (penalty 0, same as KEEP), so nothing taught the policy to avoid it, and (2) the features never described the *merged* candidate.

Changes (`--model merge --retries 2 --invalid-penalty 0.02`, `MergePolicy` in `rl_scheduler/policy.py`):
- **12 "what if I merge" features**: structural fusability, merged size, and for each of the 5 catalog tiles the estimated working set (current group alone and merged) vs fast memory. The estimate (`working_set`) costs no evaluator calls and predicts fit vs out-of-memory correctly on 99.6% of 6,693 scored moves (20 train graphs).
- **Retry on rejection**: block the rejected move and choose again at the same position, up to 2 times (each try is a counted call), with −0.02 reward per rejected try.

| Split | Metric | M4 seeds 0/1/2 | M4-merge seeds 0/1/2 | Greedy |
|---|---|---|---|---|
| Validation | latency | 0.723 / 0.723 / 0.715x | **0.710 / 0.713** / 0.720x | 0.737x |
| | calls/op | 0.52 / 0.63 / 0.72 | 0.66 / 0.56 / 0.58 | 4.39 |
| Transfer (run once) | latency | 0.776 / 0.778 / 0.780x | 0.776 / 0.802 / 0.837x | 0.756x |
| | graphs slower than baseline | 1 / 2 / 3 | 1 / **11 / 17** | |
| | worst graph | 1.12 / 1.16 / 1.16 | 1.04 / 1.31 / **2.05** | |
| Official 19 (run once) | latency | 0.875 / 0.874 / 0.869x | **0.860 / 0.863 / 0.862x** | 0.828x |
| Training cost | calls | 520–604k | 481–621k | |

Targeted official graphs (seeds 0/1/2):

| Benchmark | Greedy | M4 | M4-merge |
|---|---|---|---|
| 4 | 0.818 | 1.000 / 1.000 / 0.879 | **0.879 / 0.879 / 0.879** |
| 6 | 0.694 | 1.000 / 0.972 / 0.778 | **0.722 / 0.722 / 0.778** |
| 10 | 0.823 | 0.852 / 0.852 / 0.823 | **0.823 / 0.823 / 0.823** |
| 14 | 0.855 | 1.062 / 1.062 / 1.062 | 1.062 / 1.092 / 0.973 |
| 23 | 0.939 | 1.069 / 1.069 / 1.069 | 1.069 / 1.084 / 0.960 |

**Reading:** the memory features plus retry fix the out-of-memory failure (benchmarks 4 and 6 for every seed) and improve validation and the official graphs. But on the held-out *transfer* families, seeds 1 and 2 got much worse: many graphs end slower than baseline, up to 2.05x, mostly pointwise_dag. The harmful-move failure (benchmarks 14 and 23) is fixed for only one seed. The new features let the policy act more confidently, and on unfamiliar families it confidently accepts moves that hurt. There is still no rule against keeping a slower schedule.

## 9. Safety rule at inference: never keep a slower schedule (2026-12-01)

`--safe` (`run_episode(..., safe=True)`): if a scored move makes the schedule slower, it is treated like a rejected move (M4-merge retries up to 2 times, M4 falls back to KEEP). It costs no extra calls, because every move is already scored. By construction, the result can never be slower than the baseline. Inference only, no retraining.

**Disclosure:** this rule was added *after* the first transfer/official runs (sections 2, 3, 7, 8) showed graphs ending slower than baseline. We checked it on validation first. Transfer and official were then run once more with it.

Validation (picked nothing; same checkpoints):

| Run | argmax | safe |
|---|---|---|
| M4 seeds 0/1/2 | 0.723 / 0.723 / 0.715x (worst 1.03) | 0.720 / 0.719 / 0.715x (worst 1.00) |
| M4-merge seeds 0/1/2 | 0.710 / 0.713 / 0.720x (worst 1.04) | 0.711 / 0.717 / 0.718x (worst 1.00) |

Held-out results with the safety rule:

| Split | Greedy (1 pass) | M4 + safe, seeds 0/1/2 | M4-merge + safe, seeds 0/1/2 |
|---|---|---|---|
| Transfer: latency | **0.756x** | 0.775 / 0.774 / 0.779x | 0.777 / 0.785 / 0.783x |
| Transfer: calls/op | 3.51 | 0.53 / 0.60 / 0.66 | 0.60 / 0.67 / 0.71 |
| Transfer: worst graph | | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| Official 19: latency | **0.828x** | 0.859 / 0.856 / 0.844x | **0.836 / 0.841 / 0.839x** |
| Official 19: calls/op | 4.28 | 0.51 / 0.52 / 0.74 | 0.78 / 0.62 / 0.60 |
| Official 19: worst graph | | 1.000 / 1.000 / 0.987 | 0.987 / 0.991 / 0.987 |

**Reading:** the safety rule removes every "slower than baseline" result on both held-out sets, with no average cost on validation. With it, M4-merge is within ~1% of greedy on the official graphs (0.836–0.841x vs 0.828x) using about 1/6 of the evaluator calls. On the transfer families both models are ~2–3% behind greedy using about 1/5–1/6 of the calls. M4 + safe is slightly better on transfer, and M4-merge + safe is better on the official graphs. Raw results: `transfer_results_safe.json`, `official_results_safe.json`.

## 10. PPO instead of REINFORCE (2026-12-01)

GO trains with PPO, so we tried it on our best model. `--preset m4-merge-ppo`: same M4-merge model, features, retry and penalty. PPO (Schulman et al., 2017) reuses each 16-graph batch for 4 passes in minibatches of 256 steps, with ratio clip 0.2, gradient-norm clip 0.5 and lr 3e-4. Same data, cap and 20 epochs. Evaluated with the safety rule, like section 9.

| | REINFORCE (M4-merge) seeds 0/1/2 | PPO (M4-merge) seeds 0/1/2 | Greedy (1 pass) |
|---|---|---|---|
| Validation, best epoch | 0.710 / 0.713 / 0.720x (epochs 17/19/15) | 0.716 / 0.715 / 0.724x (epochs 8/14/19) | 0.737x |
| Validation by epoch 3 | 0.712 / 0.834 / 0.762x | 0.726 / 0.717 / 0.734x | |
| Transfer + safe | 0.777 / 0.785 / 0.783x | **0.783 / 0.776 / 0.774x** | 0.756x |
| Transfer calls/op | 0.60 / 0.67 / 0.71 | 0.69 / 0.53 / 0.48 | 3.51 |
| Official 19 + safe | **0.836 / 0.841 / 0.839x** | 0.839 / 0.845 / 0.846x | 0.828x |
| Official calls/op | 0.78 / 0.62 / 0.60 | 0.66 / 0.84 / 0.52 | 4.28 |
| Training calls | 481–621k | 572–603k | |

An extra PPO run with lr 1e-3 (seed 0) reached 0.720x, which is no better.

**Reading:** PPO **ties** REINFORCE on final quality. It is within ±0.01 on every split, slightly better on transfer and slightly worse on official. Its benefit is **faster, steadier training**: every seed reached ~0.72–0.73x by epoch 3 and none passed through an "always KEEP" phase. This matches what GO reports for PPO (faster convergence). It does not give a better final policy at this scale. Raw results: `transfer_results_safe_ppo.json`, `official_results_safe_ppo.json`; runs in `runs/m4-merge-ppo-*`.

**Note on GO:** M4-GO (section 7) and this section borrow GO's encoder and its trainer *separately*, inside our step-by-step decision loop. Neither is a faithful reproduction of GO, which decides for all ops at once and refines over a few rounds. Describe them in the report as "GO-inspired".

## 11. How far from optimal? (2026-12-01)

`scripts/optimality_gap.py` runs an exhaustive search over *every* schedule our shared moves can reach (KEEP / RETILE / FUSE, 5-tile catalog, fixed rules). It covers all validation, transfer and unseen-official graphs with ≤ 8 ops: 35 graphs, 87–54k reachable schedules each. 7 more small graphs exceeded 300k states and were skipped. Each graph is compared with one greedy pass and the recommended RL policy (M4-merge seed 0, safety rule). Raw output: `optimality_gap.txt`.

| Graphs (≤ 8 ops) | n | Optimum | Greedy (1 pass) | M4-merge + safe |
|---|---|---|---|---|
| Validation | 21 | 0.668x | 0.678x | 0.709x |
| Transfer | 11 | 0.450x | 0.451x | 0.545x |
| Official (2, 3, 4) | 3 | 0.714x | 0.722x | 0.739x |
| Exactly optimal on | | | **31 / 35** | 20 / 35 |

- **Greedy is near-optimal on small graphs.** It finds the exact optimum on 31 of 35, and its worst gap is 1.35x (validation/00074: 0.486x vs 0.359x).
- **RL is further from optimal on small graphs** than its overall results suggest. It finds the optimum on 20 of 35. On three tiny transfer graphs (4–5 ops) it stays at 1.000x while the optimum is 0.42–0.58x: it doesn't take a fusion that greedy finds immediately. Small graphs are a weak spot of the learned policy.
- **Larger graphs can't be searched exhaustively** (the number of schedules grows exponentially), so for them we only know the ordering greedy < RL, not the gap to optimal.
- **"Optimal" here means optimal within our search space.** The fixed rules exclude retention (keeping tensors in fast memory between groups), snake traversal, non-adjacent grouping and tiles outside the catalog. Section 2 of the walkthrough showed the 5-tile catalog loses ≤ 2% vs 27 tiles. The effect of retention is unmeasured and could be larger (Welder, OSDI 2023, reports large gains from choosing where intermediates live).

## 12. Results by graph size (2026-12-01)

Graph sizes: train 3–152 ops (median 32), validation 4–147 (median 31), transfer 4–152 (median 30), official 4–152 (sizes 4, 5, 5, 5, 15, 17, 19, 20, 26, 28, 31, 32, 61, 63, 63, 63, 96, 103, 103, 103, 112, 121, 150, 152). The generator targets op counts of 4–6, 15–20, 26–32, 61–63, 96–103 and 112–152, mirroring the official set.

Recommended policy (M4-merge + safe, 3 seeds pooled) vs one greedy pass, from `transfer_results_safe.json` / `official_results_safe.json`:

| Split | Size (ops) | Graphs | Greedy latency | Greedy calls/graph | RL latency | RL calls/graph | RL / greedy |
|---|---|---|---|---|---|---|---|
| Transfer | 4–8 | 18 | 0.552x | 27 | 0.637x | 5 | 1.154 |
| | 9–32 | 34 | 0.699x | 76 | 0.707x | 14 | 1.012 |
| | 33–80 | 16 | 0.878x | 204 | 0.893x | 37 | 1.017 |
| | 81–152 | 32 | 0.908x | 402 | 0.912x | 77 | **1.004** |
| Official | 4–8 | 3 | 0.722x | 20 | 0.739x | 4 | 1.024 |
| | 9–32 | 6 | 0.729x | 103 | 0.748x | 19 | 1.026 |
| | 33–80 | 3 | 0.876x | 257 | 0.880x | 38 | 1.005 |
| | 81–152 | 7 | 0.955x | 511 | 0.957x | 77 | **1.002** |

**Reading:** the RL policy's quality gap to greedy shrinks with graph size, from 15% (transfer) / 2.4% (official) on the smallest graphs to 0.4% / 0.2% on graphs with more than 80 ops. Meanwhile the absolute number of evaluator calls saved grows (402 → 77 and 511 → 77 per graph). Both methods' calls grow linearly with size (greedy ~4–5 per op, RL ≤ 1 per op), so the ratio stays ~5–6×, but the absolute saving per graph grows. The learned policy is most useful on large graphs, where its schedules are nearly as good as greedy's at a fraction of the evaluations. Its weak spot is tiny graphs (section 11). Section 13 extends this to 300–1000-op graphs.

## 13. Scaling to graphs larger than training (2026-12-01)

`scripts/large_graphs.py` generates 36 new graphs with the project generator (seed 4931, separate from training): 2 per family for the 4 training families and the 2 held-out transfer families, at about 300, 600 and 1000 ops. These are 2–7× larger than any training graph (max 152). Each graph is run with one greedy pass and the recommended policy (M4-merge seeds 0/1/2, safety rule) under the shared cap (8 × ops). Raw output: `large_graphs.json`, `large_graphs.log`.

| Size | Group | Graphs | Greedy | Greedy calls/graph | RL (3 seeds) | RL calls/graph | RL / greedy | RL worst |
|---|---|---|---|---|---|---|---|---|
| ~300 | familiar families | 8 | 0.803x | 1,329 | **0.793x** | 190 | 0.988 | 1.000 |
| | transfer families | 4 | 0.954x | 1,028 | 0.955x | 164 | 1.001 | 0.996 |
| ~600 | familiar | 8 | 0.947x | 2,562 | 0.954x | 393 | 1.007 | 0.996 |
| | transfer | 4 | 0.949x | 2,140 | 0.958x | 407 | 1.009 | 1.000 |
| ~1000 | familiar | 8 | 0.874x | 4,380 | 0.885x | 626 | 1.013 | 0.997 |
| | transfer | 4 | 0.913x | 3,482 | 0.921x | 572 | 1.009 | 0.980 |

**Reading:** the policy was never trained above 152 ops, yet it stays **within ~1% of greedy at 300–1000 ops**. It beats greedy on the 300-op familiar graphs, and no graph ends slower than baseline. It uses **6–8× fewer evaluator calls**, saving about 3,000–3,750 evaluations per 1000-op graph. Calls grow linearly with size for both methods (RL ~0.6 per op, greedy ~4–5 per op). So the local-feature policy transfers across graph size, which supports using it where evaluations are expensive and graphs are large. Gains over baseline are smaller on these large generated graphs for *both* methods (often 0.9–1.0x), so that is a property of the graphs, not of the policy.

## Limitations / open items

- Frozen argmax can end slower than the baseline on a few graphs. The `--safe` rule (section 9) removes this, but it was added after seeing the first held-out results, which must be stated in the report.
- The policy only sees the current and next group. Adding whole-graph context (M4-GO, section 7) did not help at this scale.
- Greedy here is our one-pass reference (`rl_scheduler/train.py: greedy_reference`). M2 with the shortlist tuned on validation is in `../m2` (same cap; it equals this reference at shortlist 5).
