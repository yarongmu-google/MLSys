from .costs import sample_costs
from .graph import NATIVE, Graph
from .hardware import SEEN_PRESSURE, sample_hardware

ROWS = (128, 256, 512, 1024, 2048)
MODEL_WIDTHS = (128, 256, 512, 1024)
MAX_WIDTH = 4096
HEAD_WIDTH = NATIVE
SIZE_TIERS = ((4, 6), (15, 20), (26, 32), (61, 63), (96, 103), (112, 152))


def _hidden(rng, width):
    return min(width * rng.choice((2, 4)), MAX_WIDTH)


def _mlp(g, x, hidden):
    h = g.pointwise("activation", g.linear(x, hidden))
    return g.pointwise("residual", x, g.linear(h, g.width(x)))


def _glu(g, x, hidden, norm):
    h = g.pointwise("norm", x) if norm else x
    gated = g.pointwise("gate", g.linear(h, hidden), g.linear(h, hidden))
    return g.pointwise("residual", x, g.linear(gated, g.width(x)))


def _branch(g, x, widths):
    for depth, width in enumerate(widths):
        x = g.linear(x, width)
        if depth < len(widths) - 1:
            x = g.pointwise("activation", x)
    return x


def _grow(g, target, block_size, step, value):
    value, index = step(value, 0), 1
    while g.operation_count() + block_size <= target:
        value, index = step(value, index), index + 1
    return value


def _sinks(g, values):
    consumed = {t for sources in g.inputs for t in sources}
    return [t for t in values if t not in consumed]


def residual_mlp(g, rng, target):
    width = rng.choice(MODEL_WIDTHS)
    x = g.tensor(rng.choice(ROWS), width)
    variant = rng.choice(("repeat", "bottleneck", "hourglass"))
    if variant == "hourglass":
        levels = [w for w in MODEL_WIDTHS if w <= width]
        path = levels[::-1] + levels[1:-1] if len(levels) > 1 else levels
        _grow(g, target, 2, lambda y, i: g.pointwise("activation", g.linear(y, path[i % len(path)])), x)
        return
    hiddens = [_hidden(rng, width)]
    if variant == "bottleneck":
        hiddens.append(rng.choice([w for w in MODEL_WIDTHS if w <= width]))
    _grow(g, target, 4, lambda y, i: _mlp(g, y, hiddens[i % len(hiddens)]), x)


def gated_mlp(g, rng, target):
    width = rng.choice(MODEL_WIDTHS)
    x = g.tensor(rng.choice(ROWS), width)
    hidden, norm = _hidden(rng, width), rng.random() < 0.5
    _grow(g, target, 6 if norm else 5, lambda y, _: _glu(g, y, hidden, norm), x)


def fanout(g, rng, target):
    width = rng.choice(MODEL_WIDTHS)
    x = g.tensor(rng.choice(ROWS), width)
    depth = rng.choice((1, 2)) if target >= 15 else 1
    widths = [_hidden(rng, width)] * (depth - 1) + [rng.choice(MODEL_WIDTHS)]
    count = max(3, min(40, (target + 1) // (2 * depth)))
    out = g.merge(_branch(g, x, widths) for _ in range(count))
    hidden = _hidden(rng, g.width(out))
    while g.operation_count() + 4 <= target:
        out = _mlp(g, out, hidden)


def mixed(g, rng, target):
    width = rng.choice(MODEL_WIDTHS)
    hidden = _hidden(rng, width)

    def block(live, _):
        source = rng.choice(live[-3:])
        kind = rng.choice(("mlp", "glu", "fanout", "chain"))
        if kind == "mlp":
            y = _mlp(g, source, hidden)
        elif kind == "glu":
            y = _glu(g, source, hidden, rng.random() < 0.5)
        elif kind == "fanout":
            y = g.merge(_branch(g, source, [hidden, width]) for _ in range(rng.randint(2, 3)))
        else:
            y = _branch(g, source, [width] * rng.randint(2, 3))
        if len(live) > 1 and rng.random() < 0.3:
            y = g.pointwise("gate", y, rng.choice(live[:-1]))
        return live + [y]

    live = _grow(g, target - 2, 9, block, [g.tensor(rng.choice(ROWS), width)])
    g.merge(_sinks(g, live))


def attention(g, rng, target):
    width = rng.choice(MODEL_WIDTHS)
    rows = rng.choice(ROWS[:4])
    x = g.tensor(rows, width)
    x_transposed = g.tensor(width, rows)
    heads = rng.randint(1, max(1, min(8, target // 8)))
    outputs = []
    for _ in range(heads):
        query = g.linear(x, HEAD_WIDTH)
        key_transposed = g.matmul(g.tensor(HEAD_WIDTH, width), x_transposed)
        value = g.linear(x, HEAD_WIDTH)
        scores = g.pointwise("softmax", g.matmul(query, key_transposed))
        outputs.append(g.linear(g.matmul(scores, value), width))
    out = g.pointwise("residual", x, g.merge(outputs))
    hidden = _hidden(rng, width)
    while g.operation_count() + 4 <= target:
        out = _mlp(g, out, hidden)


def pointwise_dag(g, rng, target):
    live = [g.tensor(rng.choice(ROWS), rng.choice(MODEL_WIDTHS))]
    while g.operation_count() + len(_sinks(g, live)) <= target:
        if len(live) > 1 and rng.random() < 0.4:
            live.append(g.pointwise("elementwise", *rng.sample(live[-4:], 2)))
        else:
            live.append(g.pointwise("elementwise", rng.choice(live[-3:])))
    g.merge(_sinks(g, live))


FAMILIES = dict(
    residual_mlp=residual_mlp,
    gated_mlp=gated_mlp,
    fanout=fanout,
    mixed=mixed,
    attention=attention,
    pointwise_dag=pointwise_dag,
)


def generate_problem(family, target_operations, rng, pressure_range=SEEN_PRESSURE):
    g = Graph(sample_costs(rng))
    FAMILIES[family](g, rng, target_operations)
    capacity, bandwidth = sample_hardware(rng, g.operation_count(), g.largest_tensor(), pressure_range)
    return g.problem(capacity, bandwidth)
