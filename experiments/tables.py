from collections import defaultdict
from statistics import median, quantiles


def _ratios(rows, reference):
    by_graph = defaultdict(list)
    for row in rows:
        if row["method"] == reference and row["valid"]:
            by_graph[row["split"], row["path"]].append(row["latency"])
    for row in rows:
        base = by_graph.get((row["split"], row["path"]))
        row["ratio"] = row["latency"] / median(base) if row["valid"] and base else None
    return rows


def _spread(values):
    if len(values) < 2:
        return "—"
    low, _, high = quantiles(values, n=4)
    return f"{low:.3f}–{high:.3f}"


def _table(header, lines):
    rows = [header, ["---"] * len(header), *lines]
    return "\n".join("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)


def _groups(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return sorted(groups.items(), key=lambda item: tuple(map(str, item[0])))


def _summary(rows):
    ratios = [row["ratio"] for row in rows if row["ratio"] is not None]
    return len(ratios), f"{median(ratios):.3f}" if ratios else "—", _spread(ratios)


def render(rows, config):
    reference = config["reference"]
    rows = _ratios(rows, reference)
    order = {method["name"]: index for index, method in enumerate(config["methods"])}
    by_method = lambda item: (order[item[0][0]], *map(str, item[0][1:]))

    main = []
    for (method, split), group in sorted(_groups(rows, "method", "split"), key=by_method):
        valid = sum(row["valid"] for row in group)
        calls = [row["calls"] for row in group]
        main.append([method, split, len({row["path"] for row in group}), len({row["seed"] for row in group}),
                     f"{valid / len(group):.0%}", *_summary(group)[1:], f"{median(calls):g}",
                     sum(call > row["cap"] for call, row in zip(calls, group)),
                     f"{median(row['wall_s'] for row in group) * 1000:.1f}"])

    breakdown = []
    for key in ("family", "size", "split"):
        for (method, value), group in sorted(_groups(rows, "method", key), key=by_method):
            breakdown.append([method, key, value, *_summary(group)])

    worst = []
    for (method,), group in sorted(_groups(rows, "method"), key=by_method):
        scored = [row for row in group if row["ratio"] is not None]
        if scored:
            row = max(scored, key=lambda row: row["ratio"])
            worst.append([method, row["split"], row["path"], row["family"], row["operations"],
                          f"{row['pressure']:.2f}", f"{row['ratio']:.3f}"])

    walls = {method: median(row["wall_s"] for row in group) for (method,), group in _groups(rows, "method")}
    cost = []
    for method in config["methods"]:
        training = method.get("training")
        if not training or method["name"] not in walls:
            continue
        saved = walls[reference] - walls[method["name"]]
        cost.append([method["name"], f"{training['wall_s']:.0f}", training["calls"],
                     f"{walls[method['name']] * 1000:.1f}", f"{walls[reference] * 1000:.1f}",
                     f"{training['wall_s'] / saved:.0f}" if saved > 0 else "never"])

    return "\n\n".join([
        f"# Results\n\nLatency ratio = method modeled latency ÷ `{reference}` modeled latency on the same "
        "graph (below 1 is better). Spread is the interquartile range. Cap = "
        f"{config['calls_per_op']} evaluator calls per op. Modeled latency, not hardware time.",
        "## Main comparison",
        _table(["Method", "Split", "Graphs", "Seeds", "Valid", "Median ratio", "Spread", "Median calls",
                "Over cap", "Median wall ms"], main),
        "## Breakdown by class",
        _table(["Method", "Class", "Value", "Graphs × seeds", "Median ratio", "Spread"], breakdown),
        "## Worst graph per method",
        _table(["Method", "Split", "Graph", "Family", "Ops", "Pressure", "Ratio"], worst),
        "## Cost and break-even",
        "N* = offline training wall time ÷ online wall time saved per graph against the reference. "
        "\"never\" means the method is not faster online.",
        _table(["Method", "Training s", "Training calls", "Online ms/graph", "Reference ms/graph", "N*"], cost),
    ]) + "\n"
