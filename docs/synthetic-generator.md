# Synthetic graph generator

Only 24 official benchmark graphs exist. That is too few to train a transferable
scheduling policy and still keep graphs held out for testing. `generator/` builds
many graphs that look like the official ones. Each graph is a valid contest problem
and is checked by the [project evaluator](../evaluator/README.md).

## Usage

```sh
python3 scripts/setup_vnrc.py --backend-only   # once: builds the evaluator backend
uv run python -m generator --output build/synthetic
```

Options: `--seed` (default 4930), `--train` (800), `--validation` (100),
`--test` (100), `--transfer` (100) and `--hardware` (100). The output directory
must not exist yet. The same seed always produces byte-identical files.
Generating 1,200 graphs takes about two seconds.

```text
build/synthetic/
  manifest.json
  train/00000.json …
  validation/00000.json …
  test/00000.json …
  transfer/00000.json …
  hardware/00000.json …
```

Each problem file uses the official contest format, the same as `benchmarks/*.json`.
Each `manifest.json` row has `path`, `family`, `operations`, `graph_sha256` and
`baseline_latency`: the latency of the evaluator's no-fusion baseline.
`graph_sha256` is the SHA-256 of the problem's graph fields (everything except
capacity and bandwidth) serialized as compact JSON with sorted keys. It is not
`sha256sum` of the file. Use the
baseline latency to normalize rewards across graphs of different sizes. The
manifest also records the seed, the evaluator model id, the family assigned
to each split, and which splits use held-out hardware.

## Design

All graphs come from one plain-Python graph builder (`generator/graph.py`).
`matmul` checks the inner dimensions, `pointwise` requires equal shapes, and
every op has exactly one output. Every dimension must be a multiple of 128. The
evaluator's shape rules therefore hold by construction, and no graph has a transpose.

### Families

| Family | Structure | Official look-alikes | Split |
|---|---|---|---|
| `residual_mlp` | repeated MatMul → activation → MatMul → residual-add blocks; bottleneck and hourglass variants | 1, 3, 6, 7, 9, 11, 12, 14, 15, 18, 20–24 | train, validation |
| `gated_mlp` | SwiGLU-style blocks: two projections, a gate, a projection back and a residual add; optional norm | — (the common LLM MLP) | train, validation |
| `fanout` | one shared input feeding 3–40 identical branches, joined by a merge tree, with an optional MLP tail | 4, 5, 10, 13, 17, 19 | train, validation |
| `mixed` | random mix of the blocks above with skip and gate connections; every branch rejoins the output | — | train, validation |
| `attention` | 1–8 heads of `softmax(q·kᵀ)·v`, then output projections, a residual add and an MLP tail | 8 | transfer |
| `pointwise_dag` | only Pointwise ops, with chains and diamonds | 2 | transfer |

Attention gets `kᵀ` without a transpose op: the graph takes a second input `xᵀ`
(the input stored transposed), and `kᵀ = W_k · xᵀ`. Benchmark 16 is a cost stress
test with cycling costs, so it has no generated counterpart.

### Size, cost and hardware

- **Size.** Each split cycles through families. For each family, graphs cycle
  through six op-count targets taken from the official set: 4–6, 15–20, 26–32,
  61–63, 96–103 and 112–152. Families build whole blocks, so the actual count can
  land a few ops outside the target; `operations` in the manifest is the real
  count. One attention head alone is 8 ops, so the smallest attention graphs
  have 8.
- **Costs** (`generator/costs.py`). Each graph draws one cost per role, as the
  official graphs do: MatMul 800–5000, activation 200, residual add 300–500,
  merge 100–300, and so on. Costs never scale with tensor shape; the evaluator
  already multiplies by the number of tiles.
- **Hardware** (`generator/hardware.py`). Bandwidth grows with the op count.
  Capacity is set from the largest tensor: largest tensor ÷ capacity (memory
  pressure) is drawn log-uniformly, and capacity is clamped to 25,000–800,000.
  The ratio matters because tiling decisions only become interesting when
  tensors don't fit in fast memory. Pressure above 10 is held out: every split
  except `hardware` stays at or below 10, and `hardware` draws from 10 to 30.
  The check uses the actual ratio after clamping.

### Splits

| Split | Purpose |
|---|---|
| `train` | training graphs |
| `validation` | same families, new seeds: hyperparameter and checkpoint selection |
| `test` | same families, new seeds, never used for selection: does the policy generalize to new graphs? |
| `transfer` | families never seen in training: does the policy transfer? |
| `hardware` | training families on memory pressure above 10, which no other synthetic split reaches: a per-class breakdown of tight memory |
| `benchmarks/` 1, 5, 9, 13, 17 | the 5 benchmarks released during the contest: may be used for training and tuning |
| `benchmarks/` other 19 | withheld during the contest: the final test (`official` split in the experiments) |

No generated graph has the same structure and costs as an official benchmark or
another generated graph, even with different hardware; the check uses `graph_sha256`.
It catches exact duplicates only, not the same graph with relabelled ops.

Use each split for one purpose only: gradients from `train`, hyperparameter and
checkpoint choices from `validation` (plus the 5 released benchmarks). Results
on `test`, `transfer`, `hardware` and the 19 withheld benchmarks must not guide either.

### Frozen dataset

Experiments use the default dataset: seed 4930 with the default split sizes, from
`uv run python -m generator --output build/synthetic`. The seed identifies the
dataset; the same seed always regenerates the same files.

The full size is affordable. The training split has 44,205 ops. One masked pass
over all of them, at about 11 evaluator calls per op, is roughly 486,000 calls,
or under 3 minutes of evaluator time at 0.34 ms per call.

## Comparison with the official benchmarks

Min / median / max for the default dataset (seed 4930):

| | Official (24) | Train (800) | Validation (100) | Test (100) | Transfer (100) | Hardware (100) |
|---|---|---|---|---|---|---|
| Operations | 4 / 46.5 / 152 | 3 / 32 / 153 | 4 / 31 / 147 | 3 / 30 / 157 | 4 / 29.5 / 152 | 4 / 30.5 / 148 |
| MatMul share | 0 / 0.50 / 0.76 | 0.40 / 0.50 / 0.67 | 0.46 / 0.50 / 0.60 | 0.49 / 0.50 / 0.67 | 0 / 0.26 / 0.75 | 0.45 / 0.50 / 0.60 |
| Max consumers of one tensor | 1 / 2 / 40 | 1 / 3 / 40 | 1 / 3 / 40 | 1 / 3 / 40 | 2 / 4 / 17 | 1 / 3 / 40 |
| Largest tensor ÷ capacity | 0.16 / 1.8 / 28 | 0.16 / 2.6 / 10 | 0.17 / 2.4 / 9.5 | 0.16 / 2.6 / 9.5 | 0.16 / 1.3 / 7.8 | 10 / 15 / 30 |
| Capacity | 25k / 275k / 800k | 25k / 450k / 800k | 25k / 430k / 800k | 25k / 425k / 800k | 25k / 268k / 800k | 25k / 68k / 475k |
| Bandwidth | 10 / 27.5 / 100 | 10 / 34 / 100 | 10 / 37 / 98 | 10 / 33 / 100 | 10 / 30 / 99 | 10 / 28 / 99 |

Released benchmarks 5, 9 and 13 have memory pressure above 10. The policy trains
on them, so it has seen that range: report `hardware` as a breakdown, not as a
transfer claim. Transfer claims rest on `transfer` and the 19 withheld benchmarks.

## Limitations

- The cost and hardware ranges were read from all 24 official graphs, including
  the 19 withheld ones, so the final test is not perfectly independent of the
  training data. Only aggregate ranges were used; no official graph is copied.
  Ranges rebuilt from the 5 released graphs alone would be skewed: they use only
  five MatMul costs and have memory pressure 4–28, while 17 of the 19 withheld
  graphs are below 6. Report this exposure with every official result.
- The family labels for the official graphs are a judgment from their structure;
  the official set does not name them.
- All latencies come from the project evaluator. It has not been verified
  against the competition judge (`official_equivalence_verified` is false).
