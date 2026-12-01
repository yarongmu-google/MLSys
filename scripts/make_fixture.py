"""Write the shared sample fixture: tests/fixtures/sample_graph.json.

One small synthetic *train* graph (never validation, transfer or official),
plus action traces with their expected schedules and evaluator results, so
every method can check it plays the same game and scores the same way.

    uv run python -m generator --output build/synthetic   # once, if missing
    uv run python scripts/make_fixture.py
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluator import Evaluator  # noqa: E402
from scheduling import (FUSE, KEEP, Action, TILE_SCALES, apply, check_rules,  # noqa: E402
                        decode, encode, initial_state, legal_actions)

SOURCE = "train/00145.json"   # gated_mlp, 5 ops: fusable, blocked and out-of-memory moves
OUTPUT = ROOT / "tests/fixtures/sample_graph.json"


def score(ev, schedule):
    r = ev.evaluate(schedule)
    return dict(valid=r["valid"], code=r.get("code"), total_latency=r["total_latency"])


def replay(problem, ev, actions):
    state = initial_state(ev)
    for index in actions:
        state = apply(problem, state, decode(index))
    return state


def greedy(problem, ev):
    """Take the single best-scoring move at each position (a reference trace)."""
    state, trace = initial_state(ev), []
    while not state.done:
        best = None
        for action in legal_actions(problem, state):
            nxt = apply(problem, state, action)
            r = ev.evaluate(nxt.schedule)
            if r["valid"] and (best is None or r["total_latency"] < best[0]):
                best = (r["total_latency"], action, nxt)
        _, action, state = best
        trace.append(encode(action))
    return trace


def optimum(problem, ev):
    """Exhaustive search over every schedule the shared moves can reach."""
    best, seen = None, set()
    stack = [(initial_state(ev), [])]
    while stack:
        state, trace = stack.pop()
        key = json.dumps([state.schedule, state.position])
        if key in seen:
            continue
        seen.add(key)
        if state.done:
            r = ev.evaluate(state.schedule)
            if r["valid"] and (best is None or r["total_latency"] < best[0]):
                best = (r["total_latency"], trace)
            continue
        for action in legal_actions(problem, state):
            nxt = apply(problem, state, action)
            if action.kind == KEEP or ev.evaluate(nxt.schedule)["valid"]:
                stack.append((nxt, trace + [encode(action)]))
    return best[1], len(seen)


def main():
    path = ROOT / "build/synthetic" / SOURCE
    if not path.exists():
        sys.exit("Missing build/synthetic; run: uv run python -m generator --output build/synthetic")
    problem = json.loads(path.read_text())
    with Evaluator(problem) as ev:
        start = initial_state(ev)
        traces = {"all_keep": [0] * len(start.schedule["subgraphs"]),
                  "greedy": greedy(problem, ev)}
        traces["optimum"], states = optimum(problem, ev)
        # A legal move the evaluator rejects (out of memory), to test fallbacks.
        invalid = next(
            [encode(a)] for a in legal_actions(problem, start)
            if not ev.evaluate(apply(problem, start, a).schedule)["valid"])
        traces["invalid_first_move"] = invalid
        cases = []
        for name, actions in traces.items():
            state = replay(problem, ev, actions)
            assert not check_rules(problem, state.schedule, start.schedule), name
            cases.append(dict(name=name, actions=actions, schedule=state.schedule,
                              position=state.position, expected=score(ev, state.schedule)))
        fixture = dict(
            description="Shared sample graph for issue #6. Replay `actions` (encoded: "
                        "0=KEEP, 1..T=RETILE t-1, T+1..2T=FUSE t-T-1) from initial_state "
                        "with scheduling.apply and compare to `schedule` and `expected`.",
            source=dict(dataset="generator seed 4930", path=SOURCE, family="gated_mlp"),
            evaluator=ev.configuration,
            tile_scales=TILE_SCALES,
            problem=problem,
            baseline=start.schedule,
            baseline_latency=ev.baseline()["evaluation"]["total_latency"],
            legal_actions_at_start=[encode(a) for a in legal_actions(problem, start)],
            reachable_states=states,
            cases=cases,
        )
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(fixture, indent=1) + "\n")
    print(f"Wrote {OUTPUT.relative_to(ROOT)}")
    for case in cases:
        e = case["expected"]
        print(f"  {case['name']:<20} actions={case['actions']} valid={e['valid']} "
              f"latency={e['total_latency']} code={e['code']}")


if __name__ == "__main__":
    main()
