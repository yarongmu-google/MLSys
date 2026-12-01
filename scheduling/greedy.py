"""M2: bounded joint greedy over the shared moves (#15).

One left-to-right pass over the groups, using the same moves, rules and
counted evaluator as every other method (scheduling.actions, scheduling.counter).
At each position it scores a shortlist of moves and keeps the best valid one:

    KEEP                       free (the current schedule is already scored)
    RETILE(t)  for t in the shortlist
    FUSE(t)    for t in the shortlist, only if the merge passes the cheap
               structural check; FUSE keeps the cursor on the merged group,
               so the pass can fuse a run of groups one by one

Ties go to the later move in that order (FUSE over RETILE over KEEP), the same
as the one-pass reference in rl_scheduler.train.greedy_reference.

Tuning knob (one): `shortlist`, the number of catalog tiles tried per move kind.
Tiles are ranked by how often each tile has won so far in this pass (ties go to
catalog order, which is itself ordered by usefulness). shortlist=5 (or None)
tries every tile and is exactly the full one-pass reference; shortlist=1 tries
one RETILE and one FUSE per position, roughly a third of the calls.

The pass stops when the counter's cap is reached and returns the best valid
schedule found so far. The starting baseline is free, so there always is one.
`allowed` restricts the move kinds for gain attribution: {"keep", "fuse"} is
fusion-only, {"keep", "retile"} is tile-only.
"""
import time

from .actions import FUSE, KEEP, RETILE, TILE_SCALES, Action, apply, initial_state, legal_actions

ALL_KINDS = frozenset({KEEP, RETILE, FUSE})


def _ranked_tiles(wins):
    return sorted(range(len(TILE_SCALES)), key=lambda t: (-wins[t], t))


def greedy(problem, counter, *, shortlist=None, allowed=None, trace=False):
    """Run one bounded greedy pass. Returns a result dict (see bottom).

    `counter` is a scheduling.CountedEvaluator for this problem; it holds the cap.
    """
    allowed = ALL_KINDS if allowed is None else frozenset(allowed) | {KEEP}
    k = len(TILE_SCALES) if shortlist is None else max(1, min(int(shortlist), len(TILE_SCALES)))
    start = time.perf_counter()
    state = initial_state(counter.evaluator)
    latency = counter.baseline_latency
    wins = [0] * len(TILE_SCALES)
    steps = []
    while not state.done and not counter.exhausted:
        tiles = set(_ranked_tiles(wins)[:k])
        candidates = [a for a in legal_actions(problem, state)
                      if a.kind in allowed and (a.kind == KEEP or a.tile in tiles)]
        best_latency, best_state, best_action = latency, None, None
        for action in candidates:
            nxt = apply(problem, state, action)
            result = counter.score(nxt.schedule)
            if result["valid"] and result["total_latency"] <= best_latency:
                best_latency, best_state, best_action = result["total_latency"], nxt, action
        if best_state is None:          # nothing valid improved or tied: KEEP
            best_action = Action(KEEP)
            best_state = apply(problem, state, best_action)
        if best_action.kind != KEEP:
            wins[best_action.tile] += 1
        if trace:
            steps.append(dict(position=state.position, move=best_action.kind, tile=best_action.tile,
                              tried=len(candidates), latency=best_latency, calls=counter.calls))
        latency, state = best_latency, best_state
    result = dict(schedule=state.schedule, latency=latency, ratio=latency / counter.baseline_latency,
                  finished=state.done, seconds=time.perf_counter() - start, **counter.summary())
    if trace:
        result["trace"] = steps
    return result
