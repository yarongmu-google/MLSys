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
`--transfer` (100). The output directory must not exist yet. The same seed
always produces byte-identical files. Generating 1,000 graphs takes about a second.

```text
build/synthetic/
  manifest.json
  train/00000.json …
  validation/00000.json …
  transfer/00000.json …
```

Each problem file uses the official contest format, the same as `benchmarks/*.json`.
Each `manifest.json` row has `path`, `family`, `operations`, `graph_sha256` and
`baseline_latency`: the latency of the evaluator's no-fusion baseline.
`graph_sha256` is the SHA-256 of the problem's graph fields (everything except
capacity and bandwidth) serialized as compact JSON with sorted keys. It is not
`sha256sum` of the file. Use the
baseline latency to normalize rewards across graphs of different sizes. The
manifest also records the seed, the evaluator model id and the family assigned
to each split.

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
  Capacity is set from the largest tensor: largest tensor ÷ capacity is drawn
  log-uniformly from 0.15 to 30, and capacity is clamped to 25,000–800,000. The
  ratio matters because tiling decisions only become interesting when tensors
  don't fit in fast memory.

### Splits

| Split | Purpose |
|---|---|
| `train` | training graphs |
| `validation` | same families, new seeds: does the policy generalize to new graphs? |
| `transfer` | families never seen in training: does the policy transfer? |
| `benchmarks/` | the official 24, used only as the final test |

No generated graph has the same structure and costs as an official benchmark or
another generated graph, even with different hardware; the check uses `graph_sha256`.

## Comparison with the official benchmarks

Min / median / max for the default dataset (seed 4930):

| | Official (24) | Train (800) | Transfer (100) |
|---|---|---|---|
| Operations | 4 / 46.5 / 152 | 3 / 32 / 152 | 4 / 29.5 / 152 |
| MatMul share | 0 / 0.50 / 0.76 | 0.43 / 0.50 / 0.67 | 0 / 0.26 / 0.75 |
| Max consumers of one tensor | 1 / 2 / 40 | 1 / 3 / 40 | 2 / 4 / 17 |
| Largest tensor ÷ capacity | 0.16 / 1.75 / 28 | 0.16 / 3.1 / 30 | 0.16 / 2.1 / 22 |
| Capacity | 25k / 275k / 800k | 25k / 265k / 800k | 25k / 158k / 800k |
| Bandwidth | 10 / 27.5 / 100 | 10 / 34 / 100 | 10 / 30 / 99 |

## Limitations

- The cost and hardware ranges were read from the 24 official graphs, so those
  graphs are not perfectly independent of the training data. Only aggregate
  ranges were used; no official graph is copied.
- The family labels for the official graphs are a judgment from their structure;
  the official set does not name them.
- All latencies come from the project evaluator. It has not been verified
  against the competition judge (`official_equivalence_verified` is false).
