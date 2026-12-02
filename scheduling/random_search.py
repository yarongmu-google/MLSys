"""M1 random search and the upper-bound reference (#7).

Both use the same moves, rules and counted evaluator as every other method
(scheduling.actions, scheduling.counter).

A *rollout* walks the groups left to right once, choosing one legal move at
each position: first a move kind (KEEP, RETILE, FUSE) with the given weights
among the kinds that are legal there, then a catalog tile uniformly. Two
scoring modes:

    check="step"  score every RETILE/FUSE as it is taken; an invalid move is
                  replaced by KEEP, so the rollout always ends valid. Shared
                  prefixes are cached by the counter, so they are free.
    check="end"   apply every move blindly and score only the finished
                  schedule (one call per sample; it may be invalid).

M1 `random_search` draws independent seeded rollouts until the cap is reached
(or `patience` samples in a row cost no new call, i.e. the reachable space is
used up) and returns the best valid schedule seen. The baseline is free and
always a candidate, so the result is never worse than the default.

`upper_bound` is a reference ceiling, not a competing method: it gets a larger
cap (10 x the common cap in the experiments). It runs greedy at every
shortlist size on one shared counter, then mutates the best move sequence
(each move is redrawn with probability `epsilon`) and keeps any rollout that
is at least as good, until the cap or `patience` runs out.
"""
import random
import time

from .actions import FUSE, KEEP, RETILE, TILE_SCALES, Action, apply, initial_state, legal_actions
from .greedy import greedy

KINDS = (KEEP, RETILE, FUSE)


def _draw(rng, legal, weights):
    kinds = [kind for kind in KINDS if any(a.kind == kind for a in legal) and weights[kind] > 0]
    kind = rng.choices(kinds, [weights[kind] for kind in kinds])[0]
    return rng.choice([a for a in legal if a.kind == kind])


def rollout(problem, counter, rng, weights, check="step", guide=None, epsilon=1.0):
    """One pass over the groups. Returns (schedule, latency or None if invalid, moves taken)."""
    if check not in ("step", "end"):
        raise ValueError(f"unknown check mode {check!r}")
    state, latency, moves = initial_state(counter.evaluator), counter.baseline_latency, []
    while not state.done:
        legal = legal_actions(problem, state)
        step = len(moves)
        if guide is not None and step < len(guide) and guide[step] in legal and rng.random() >= epsilon:
            action = guide[step]
        else:
            action = _draw(rng, legal, weights)
        nxt = apply(problem, state, action)
        if check == "step" and action.kind != KEEP:
            result = counter.score(nxt.schedule)
            if result.get("code") == "budget_exhausted":
                break                    # state is the last scored, valid schedule
            if not result["valid"]:
                action, nxt = Action(KEEP), apply(problem, state, Action(KEEP))
            else:
                latency = result["total_latency"]
        moves.append(action)
        state = nxt
    if check == "end":
        result = counter.score(state.schedule)
        latency = result["total_latency"] if result["valid"] else None
    return state.schedule, latency, moves


def _result(schedule, latency, counter, start, **extra):
    return dict(schedule=schedule, latency=latency, ratio=latency / counter.baseline_latency,
                seconds=time.perf_counter() - start, **extra, **counter.summary())


def random_search(problem, counter, *, seed=0, check="step", keep=1.0, retile=1.0, fuse=1.0, patience=100):
    """M1: independent seeded rollouts until the cap; best valid schedule wins."""
    start, rng = time.perf_counter(), random.Random(seed)
    weights = {KEEP: keep, RETILE: retile, FUSE: fuse}
    best_schedule, best = initial_state(counter.evaluator).schedule, counter.baseline_latency
    samples = idle = 0
    while not counter.exhausted and idle < patience:
        before = counter.calls
        schedule, latency, _ = rollout(problem, counter, rng, weights, check)
        samples += 1
        if latency is not None and latency < best:
            best_schedule, best = schedule, latency
        idle = idle + 1 if counter.calls == before else 0
    return _result(best_schedule, best, counter, start, samples=samples)


def upper_bound(problem, counter, *, seed=0, epsilon=0.1, patience=200):
    """Reference ceiling: greedy at every shortlist size, then mutation search from the best."""
    start, rng = time.perf_counter(), random.Random(seed)
    best, moves, best_schedule = counter.baseline_latency, [], initial_state(counter.evaluator).schedule
    for k in range(len(TILE_SCALES), 0, -1):
        result = greedy(problem, counter, shortlist=k, trace=True)
        if result["latency"] < best:
            best, best_schedule = result["latency"], result["schedule"]
            moves = [Action(step["move"], step["tile"]) for step in result["trace"]]
    weights = {KEEP: 1.0, RETILE: 1.0, FUSE: 1.0}
    samples = idle = 0
    while not counter.exhausted and idle < patience:
        before = counter.calls
        schedule, latency, taken = rollout(problem, counter, rng, weights, "step", guide=moves, epsilon=epsilon)
        samples += 1
        if latency is not None and latency <= best:     # ties move the incumbent along a plateau
            best, best_schedule, moves = latency, schedule, taken
        idle = idle + 1 if counter.calls == before else 0
    return _result(best_schedule, best, counter, start, samples=samples)
