# Results

Latency ratio = method modeled latency ÷ `M0 default` modeled latency on the same graph (below 1 is better). Spread is the interquartile range. Cap = 8 evaluator calls per op. Modeled latency, not hardware time.

## Main comparison

| Method | Split | Graphs | Seeds | Valid | Median ratio | Spread | Median calls | Over cap | Median wall ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 default | hardware | 100 | 1 | 100% | 1.000 | 1.000–1.000 | 1 | 0 | 3.2 |
| M0 default | official | 19 | 1 | 100% | 1.000 | 1.000–1.000 | 1 | 0 | 3.8 |
| M0 default | test | 100 | 1 | 100% | 1.000 | 1.000–1.000 | 1 | 0 | 3.0 |
| M0 default | transfer | 100 | 1 | 100% | 1.000 | 1.000–1.000 | 1 | 0 | 3.2 |
| M2 tuned greedy | hardware | 100 | 1 | 100% | 0.843 | 0.564–0.916 | 90.5 | 0 | 66.1 |
| M2 tuned greedy | official | 19 | 1 | 100% | 0.855 | 0.722–0.939 | 114 | 0 | 166.9 |
| M2 tuned greedy | test | 100 | 1 | 100% | 0.804 | 0.672–0.928 | 77 | 0 | 49.5 |
| M2 tuned greedy | transfer | 100 | 1 | 100% | 0.864 | 0.667–0.950 | 70 | 0 | 54.6 |
| M5 beam | hardware | 100 | 1 | 100% | 0.991 | 0.566–1.000 | 13 | 0 | 20.2 |
| M5 beam | official | 19 | 1 | 100% | 0.908 | 0.750–0.982 | 37 | 0 | 47.4 |
| M5 beam | test | 100 | 1 | 100% | 0.934 | 0.820–0.985 | 16.5 | 0 | 17.8 |
| M5 beam | transfer | 100 | 1 | 100% | 0.943 | 0.684–0.998 | 22 | 0 | 25.1 |
| M5 + MatMul chains | hardware | 100 | 1 | 100% | 0.920 | 0.625–0.971 | 24.5 | 0 | 14.8 |
| M5 + MatMul chains | official | 19 | 1 | 100% | 0.853 | 0.694–0.954 | 45 | 0 | 29.3 |
| M5 + MatMul chains | test | 100 | 1 | 100% | 0.877 | 0.726–0.945 | 19.5 | 0 | 9.2 |
| M5 + MatMul chains | transfer | 100 | 1 | 100% | 0.850 | 0.613–0.992 | 23 | 0 | 18.9 |
| M5 original, uncapped (reference) | official | 19 | 1 | 100% | 0.927 | 0.750–0.982 | 182 | 6 | 378.1 |

## Breakdown by class

| Method | Class | Value | Graphs × seeds | Median ratio | Spread |
| --- | --- | --- | --- | --- | --- |
| M0 default | family | attention | 50 | 1.000 | 1.000–1.000 |
| M0 default | family | fanout | 50 | 1.000 | 1.000–1.000 |
| M0 default | family | gated_mlp | 50 | 1.000 | 1.000–1.000 |
| M0 default | family | mixed | 50 | 1.000 | 1.000–1.000 |
| M0 default | family | official | 19 | 1.000 | 1.000–1.000 |
| M0 default | family | pointwise_dag | 50 | 1.000 | 1.000–1.000 |
| M0 default | family | residual_mlp | 50 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | family | attention | 50 | 0.888 | 0.790–0.945 |
| M2 tuned greedy | family | fanout | 50 | 0.821 | 0.679–0.981 |
| M2 tuned greedy | family | gated_mlp | 50 | 0.727 | 0.598–0.869 |
| M2 tuned greedy | family | mixed | 50 | 0.869 | 0.723–0.931 |
| M2 tuned greedy | family | official | 19 | 0.855 | 0.722–0.939 |
| M2 tuned greedy | family | pointwise_dag | 50 | 0.792 | 0.573–0.969 |
| M2 tuned greedy | family | residual_mlp | 50 | 0.797 | 0.606–0.919 |
| M5 beam | family | attention | 50 | 0.936 | 0.804–0.984 |
| M5 beam | family | fanout | 50 | 0.910 | 0.799–0.983 |
| M5 beam | family | gated_mlp | 50 | 1.000 | 0.918–1.000 |
| M5 beam | family | mixed | 50 | 0.964 | 0.732–0.992 |
| M5 beam | family | official | 19 | 0.908 | 0.750–0.982 |
| M5 beam | family | pointwise_dag | 50 | 0.984 | 0.483–1.000 |
| M5 beam | family | residual_mlp | 50 | 0.947 | 0.574–1.000 |
| M5 + MatMul chains | family | attention | 50 | 0.844 | 0.681–0.934 |
| M5 + MatMul chains | family | fanout | 50 | 0.900 | 0.674–0.924 |
| M5 + MatMul chains | family | gated_mlp | 50 | 0.985 | 0.918–0.997 |
| M5 + MatMul chains | family | mixed | 50 | 0.877 | 0.646–0.939 |
| M5 + MatMul chains | family | official | 19 | 0.853 | 0.694–0.954 |
| M5 + MatMul chains | family | pointwise_dag | 50 | 0.984 | 0.483–1.000 |
| M5 + MatMul chains | family | residual_mlp | 50 | 0.796 | 0.609–0.942 |
| M5 original, uncapped (reference) | family | official | 19 | 0.927 | 0.750–0.982 |
| M0 default | size | large | 103 | 1.000 | 1.000–1.000 |
| M0 default | size | medium | 99 | 1.000 | 1.000–1.000 |
| M0 default | size | small | 117 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | size | large | 103 | 0.947 | 0.867–0.979 |
| M2 tuned greedy | size | medium | 99 | 0.850 | 0.679–0.913 |
| M2 tuned greedy | size | small | 117 | 0.711 | 0.598–0.832 |
| M5 beam | size | large | 103 | 0.986 | 0.939–1.000 |
| M5 beam | size | medium | 99 | 0.961 | 0.720–0.998 |
| M5 beam | size | small | 117 | 0.819 | 0.568–0.982 |
| M5 + MatMul chains | size | large | 103 | 0.953 | 0.910–0.986 |
| M5 + MatMul chains | size | medium | 99 | 0.885 | 0.658–0.945 |
| M5 + MatMul chains | size | small | 117 | 0.723 | 0.590–0.905 |
| M5 original, uncapped (reference) | size | large | 7 | 0.965 | 0.950–0.992 |
| M5 original, uncapped (reference) | size | medium | 6 | 0.952 | 0.857–0.989 |
| M5 original, uncapped (reference) | size | small | 6 | 0.693 | 0.492–0.782 |
| M0 default | split | hardware | 100 | 1.000 | 1.000–1.000 |
| M0 default | split | official | 19 | 1.000 | 1.000–1.000 |
| M0 default | split | test | 100 | 1.000 | 1.000–1.000 |
| M0 default | split | transfer | 100 | 1.000 | 1.000–1.000 |
| M2 tuned greedy | split | hardware | 100 | 0.843 | 0.564–0.916 |
| M2 tuned greedy | split | official | 19 | 0.855 | 0.722–0.939 |
| M2 tuned greedy | split | test | 100 | 0.804 | 0.672–0.928 |
| M2 tuned greedy | split | transfer | 100 | 0.864 | 0.667–0.950 |
| M5 beam | split | hardware | 100 | 0.991 | 0.566–1.000 |
| M5 beam | split | official | 19 | 0.908 | 0.750–0.982 |
| M5 beam | split | test | 100 | 0.934 | 0.820–0.985 |
| M5 beam | split | transfer | 100 | 0.943 | 0.684–0.998 |
| M5 + MatMul chains | split | hardware | 100 | 0.920 | 0.625–0.971 |
| M5 + MatMul chains | split | official | 19 | 0.853 | 0.694–0.954 |
| M5 + MatMul chains | split | test | 100 | 0.877 | 0.726–0.945 |
| M5 + MatMul chains | split | transfer | 100 | 0.850 | 0.613–0.992 |
| M5 original, uncapped (reference) | split | official | 19 | 0.927 | 0.750–0.982 |

## Worst graph per method

| Method | Split | Graph | Family | Ops | Pressure | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| M0 default | official | benchmarks/mlsys-2026-2.json | official | 5 | 1.64 | 1.000 |
| M2 tuned greedy | transfer | transfer/00007.json | pointwise_dag | 62 | 5.24 | 1.000 |
| M5 beam | test | test/00000.json | residual_mlp | 4 | 6.17 | 1.000 |
| M5 + MatMul chains | transfer | transfer/00009.json | pointwise_dag | 100 | 0.90 | 1.000 |
| M5 original, uncapped (reference) | official | benchmarks/mlsys-2026-21.json | official | 152 | 0.16 | 0.997 |

## Cost and break-even

N* = offline training wall time ÷ online wall time saved per graph against the reference. "never" means the method is not faster online.

| Method | Training s | Training calls | Online ms/graph | Reference ms/graph | N* |
| --- | --- | --- | --- | --- | --- |
