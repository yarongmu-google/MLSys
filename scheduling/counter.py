"""Stand-in for the shared evaluator call counter (#15).

Same signature as the interface proposed to Binh on #6, so his version can
replace this one with a one-line import change. Counting rules agreed with Nam:

  1. Repeats are free: a schedule already scored is answered from a cache and
     not counted. Invalid schedules count (the evaluator still did the work).
  2. Past the cap, score() returns valid=False, code="budget_exhausted" and
     `exhausted` is True; the method returns its best valid schedule so far.
     The baseline every method starts from is free.
  3. The cap scales with graph size: default_cap(problem) = 8 x operations.
"""
import json
import time

CALLS_PER_OP = 8


def default_cap(problem):
    return CALLS_PER_OP * len(problem["op_types"])


def _key(schedule):
    return json.dumps(schedule, sort_keys=True, separators=(",", ":"))


class CountedEvaluator:
    def __init__(self, evaluator, cap):
        if type(cap) is not int or cap < 0:
            raise ValueError("cap must be a nonnegative integer")
        self.evaluator, self.cap = evaluator, cap
        self.calls = self.invalid = 0
        self.wall_time = 0.0
        self._cache = {}
        baseline = evaluator.baseline()          # free for every method
        schedule = dict(baseline["schedule"])
        schedule.pop("subgraph_latencies", None)
        self._cache[_key(schedule)] = baseline["evaluation"]
        self.baseline_latency = baseline["evaluation"]["total_latency"]

    @property
    def exhausted(self):
        return self.calls >= self.cap

    def score(self, schedule):
        """Same result dict as Evaluator.evaluate, counted against the cap."""
        key = _key(schedule)
        if key in self._cache:
            return self._cache[key]
        if self.exhausted:
            return dict(valid=False, total_latency=None, code="budget_exhausted")
        start = time.perf_counter()
        result = self.evaluator.evaluate(schedule)
        self.wall_time += time.perf_counter() - start
        self.calls += 1
        self.invalid += not result["valid"]
        self._cache[key] = result
        return result

    def summary(self):
        return dict(calls=self.calls, invalid=self.invalid, cap=self.cap,
                    exhausted=self.exhausted, wall_time=self.wall_time)
