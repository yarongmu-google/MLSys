# Learning Transferable Graph-Scheduling Policies for Memory-Constrained AI Accelerators

CIS 4930 / 6930 ML for Computer Systems, Fall 2026, Group 10.

## Problem

An ML workload is a DAG of operations (MatMul, pointwise) that runs on an accelerator with a small
fast memory. A schedule decides which operations are **fused** into one subgraph and which **tile**
size `[w, h, k]` each subgraph uses; together they set how much data moves between slow and fast
memory, and so the latency. The task comes from the
[MLSys 2026 Graph Scheduling Contest](docs/contest/README.md) (problem statement:
[docs/contest/PROBLEM.md](docs/contest/PROBLEM.md)).

We ask whether **one learned policy, trained on synthetic graphs, can pick fusion and tiles on graphs
it never saw with latency close to a tuned search baseline while using far fewer evaluator calls**.
Every method plays the same game: the same moves, the same evaluator and the same budget of
**8 evaluator calls per operation**, counted by one shared counter. Latency is modeled latency from a
pinned evaluator, not hardware time.

## Methods

| ID | Method | Kind | Code | Details |
|---|---|---|---|---|
| M0 | Default: one op per subgraph, native tiles | non-ML | [experiments/methods.py](experiments/methods.py) | — |
| M1 | Seeded random search over the shared moves, tuned on validation | non-ML | [scheduling/random_search.py](scheduling/random_search.py) | [docs/results/m1](docs/results/m1/README.md) |
| M2 | Bounded joint greedy (fusion + tiles), shortlist tuned on validation | non-ML, **main baseline** | [scheduling/greedy.py](scheduling/greedy.py) | [docs/results/m2](docs/results/m2/README.md) |
| M4 | Transferable REINFORCE policy (actor-critic MLP), trained once, run frozen | **ML, ours** | [rl_scheduler/](rl_scheduler/README.md) | [docs/results/m4](docs/results/m4/README.md) |
| M5 | Port of the Track A winner's beam search, plus its MatMul-chain move | non-ML, contest winner | [scheduling/beam.py](scheduling/beam.py) | [docs/results/m5](docs/results/m5/README.md) |
| — | Upper bound: M1's search at 10× the cap | reference | [scheduling/random_search.py](scheduling/random_search.py) | [docs/results/m1](docs/results/m1/README.md) |

M3 (per-graph REINFORCE) was descoped; its early per-benchmark version is in
[notebooks/rl_per_benchmark_experiment.ipynb](notebooks/rl_per_benchmark_experiment.ipynb).

## Data and splits

- **Synthetic graphs** from [generator/](generator/) (design: [docs/synthetic-generator.md](docs/synthetic-generator.md)),
  frozen by seed 4930: 800 `train`, 100 `validation`, 100 `test` (training families),
  100 `transfer` (two families never seen in training) and 100 `hardware` (training families under
  tighter memory than any training graph).
- **Official benchmarks** in [benchmarks/](benchmarks/): the 5 released during the contest
  (1, 5, 9, 13, 17) may be used for training and tuning; the 19 withheld ones (`official`) are test only.
- Methods train and tune only on `train`, `validation` and the released 5. The experiment runner
  refuses to report on those splits ([experiments/splits.py](experiments/splits.py)).

## Install

Needs [uv](https://docs.astral.sh/uv/), Python 3.12 (uv fetches it), Git, CMake and a C++20 compiler.
Tested on Linux and macOS.

```sh
git clone https://github.com/phuchoang2603/usf-cis4930.git && cd usf-cis4930
uv sync --group rl                           # Python deps, including torch for M4
python3 scripts/setup_vnrc.py --backend-only # build the pinned evaluator backend into build/evaluator/
bash scripts/check.sh                        # run the test suite (76 tests)
```

## Reproduce the main results table (one command)

```sh
bash scripts/reproduce.sh
```

It builds the evaluator if needed, generates the frozen dataset, runs every method in
[experiments/main.json](experiments/main.json) on `official`, `test`, `transfer` and `hardware`, and
writes `build/results/results.jsonl` (one row per graph × method × seed) and `build/results/tables.md`.
A full sequential run takes about 3 hours on one core, almost all of it M1 and the 10× upper bound;
the runner resumes, so an interrupted run picks up where it stopped.

The committed run is in [docs/results/main/](docs/results/main/) (3,528 rows, all valid, no method
over the cap). To re-render its tables from the committed rows in seconds:

```sh
bash scripts/reproduce.sh docs/results/main
```

M4 uses the committed checkpoints in `docs/results/m4/runs/` (no retraining). To retrain them, see
[rl_scheduler/README.md](rl_scheduler/README.md). Each `docs/results/<method>/README.md` has the
commands for that method's tuning, ablations and extra checks.

## Results

Geometric mean of latency ÷ M0 default on the same graph (lower is better), from
[docs/results/main/results.jsonl](docs/results/main/results.jsonl). Seeds: M1 and M4 have 3, the
rest are deterministic. Medians, interquartile ranges, a per-family and per-size breakdown and the
worst graph per method are in [docs/results/main/tables.md](docs/results/main/tables.md).

| Method | official (19) | transfer (100) | hardware (100) | test (100) | calls / op (official) |
|---|---|---|---|---|---|
| M0 default | 1.000 | 1.000 | 1.000 | 1.000 | 0.02 |
| M1 random search | 0.926 | 0.847 | 0.924 | 0.873 | 8.00 |
| M2 tuned greedy | 0.829 | 0.769 | 0.706 | 0.767 | 2.41 |
| **M4 transferable RL (ours)** | 0.839 | 0.789 | 0.720 | 0.780 | **0.66** |
| M5 beam | 0.835 | 0.752 | 0.765 | 0.851 | 0.91 |
| M5 + MatMul chains | **0.793** | **0.719** | 0.770 | 0.804 | 0.88 |
| M5 original, uncapped (reference) | 0.838 | — | — | — | 12.00 |
| Upper bound (10× cap) | 0.826 | 0.767 | **0.703** | 0.767 | 79.22 |

Main findings:

- **Is it better?** No on latency: frozen M4 is within about 1–3% of tuned greedy on every held-out
  split, including the 19 withheld benchmarks and the unseen families. It uses about **3.6× fewer
  evaluator calls** (0.66 vs 2.41 calls/op on `official`).
- **Ceiling.** At 10× the cap, search improves on greedy by under 0.5%, and exhaustive search on
  ≤ 8-op graphs ([docs/results/m4/optimality_gap.txt](docs/results/m4/optimality_gap.txt)) finds
  greedy at or near the optimum. The only clear gain comes from a move outside the shared move
  space (M5's MatMul chains).
- **Why / ablation.** Fusion-only vs tile-only greedy ([docs/results/m2](docs/results/m2/README.md))
  shows most of the gain comes from fusion. M4 feature and architecture variants (merge features,
  GO-style graph encoder) are in [docs/results/m4](docs/results/m4/README.md).
- **Where it fails.** M4's worst case is a 4-op pointwise graph under very high memory pressure
  (2.4× greedy's latency); per-family results are in the breakdown table.
- **Transfer.** M4 holds its gap to greedy on unseen families, the withheld benchmarks, tighter
  memory, and 300–1000-op graphs far larger than any training graph
  ([docs/results/m4/large_graphs.json](docs/results/m4/large_graphs.json)).
- **Cost.** Training takes 655 s and 536,787 evaluator calls. Saving 11 ms of online time per graph
  against greedy, it breaks even after about **58,500 graphs** (cost table in
  [docs/results/main/tables.md](docs/results/main/tables.md)).

## Repository layout

```
benchmarks/          24 official contest graphs (+ mermaid diagrams)
evaluator/           Python wrapper around the pinned C++ latency model (README inside)
generator/           synthetic graph families and the frozen dataset splits
scheduling/          shared moves and counter (actions.py, counter.py), M1, M2, M5
rl_scheduler/        M4: environment, policies, training, evaluation (README inside)
experiments/         runner, method registry, splits, tables; main.json is the main config
scripts/             reproduce.sh, setup, tuning and one-off analysis scripts
tests/               unit tests (bash scripts/check.sh)
notebooks/           walkthrough of the shared game; early per-benchmark RL experiment
docs/results/        main/ = main table; m1, m2, m4, m5 = per-method tuning, ablations and logs
docs/evaluator/      evaluator validation against the contest spec
docs/contest/        upstream contest README, PROBLEM.md, mlsys.h, leaderboards
docs/research/       literature notes; docs/references/ holds the GO paper
docs/proposal.pdf    project proposal
```

`build/` and `external/` are generated (dataset, evaluator build, cloned reference solvers) and are
not committed.

## Team and contributions

| Member | GitHub | Contributions |
|---|---|---|
| Hoang Nam Tran | [@hoangnam310](https://github.com/hoangnam310) | Shared scheduling interface, moves and counter (#6); M2 greedy and gain attribution (#15, taken over from Binh); M4 transferable RL, ablations and large-graph check (#6) |
| Xuan Phuc Hoang | [@phuchoang2603](https://github.com/phuchoang2603) | Evaluator setup and validation; synthetic generator and frozen splits (#5, #18); experiment runner and main results table (#10, #11) |
| Hai Binh Tran | [@binh0401](https://github.com/binh0401) | Evaluator verification (#4); M5 port of the contest winner's beam search, sanity check and tuning (#24) |
| Quynh Giang Ho | [@Shepe1304](https://github.com/Shepe1304) | M0 default and M1 random search, greedy tuning, upper-bound reference (#7, #16) |

All four wrote the report and presentation (#19). Numbers are GitHub issues in this repository.

## AI use

We used AI coding assistants, including Claude Code, to write and refactor code, run experiments
and draft documentation. Every result in this repository comes from code in this repository run on
the committed configs; team members reviewed the code and checked the numbers.

## License and credits

Apache 2.0 ([LICENSE](LICENSE)), inherited from the contest repository. The evaluator backend is
built from the pinned [VNRC submission](https://github.com/huawei-csl/mlsys-2026-graph-scheduling-vnrc-submission)
and M5 ports [Team Vinci's solver](https://github.com/wenqi-deng/mlsys-2026-graph-scheduler)
(Apache 2.0); both are fetched at pinned commits by the setup scripts, not vendored.
