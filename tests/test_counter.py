import json
from pathlib import Path
import unittest

from evaluator import Evaluator
from scheduling import (FUSE, Action, CountedEvaluator, apply, decode, default_cap,
                        initial_state)

FIXTURE = json.loads((Path(__file__).resolve().parent / "fixtures/sample_graph.json").read_text())


class CounterTests(unittest.TestCase):
    def setUp(self):
        self.problem = FIXTURE["problem"]
        self.ev = Evaluator(self.problem)
        self.addCleanup(self.ev.close)

    def case(self, name):
        state = initial_state(self.ev)
        for i in next(c for c in FIXTURE["cases"] if c["name"] == name)["actions"]:
            state = apply(self.problem, state, decode(i))
        return state.schedule

    def test_baseline_and_repeats_are_free(self):
        counter = CountedEvaluator(self.ev, cap=10)
        self.assertTrue(counter.score(initial_state(self.ev).schedule)["valid"])
        self.assertEqual(counter.calls, 0)
        schedule = self.case("greedy")
        first = counter.score(schedule)
        self.assertEqual(counter.score(schedule), first)
        self.assertEqual(counter.calls, 1)

    def test_invalid_counts(self):
        counter = CountedEvaluator(self.ev, cap=10)
        self.assertFalse(counter.score(self.case("invalid_first_move"))["valid"])
        self.assertEqual((counter.calls, counter.invalid), (1, 1))

    def test_cap_returns_budget_exhausted(self):
        counter = CountedEvaluator(self.ev, cap=1)
        counter.score(self.case("greedy"))
        self.assertTrue(counter.exhausted)
        result = counter.score(self.case("optimum"))
        self.assertEqual(result["code"], "budget_exhausted")
        self.assertEqual(counter.calls, 1)
        self.assertTrue(counter.score(self.case("greedy"))["valid"])  # cached still works

    def test_default_cap(self):
        self.assertEqual(default_cap(self.problem), 8 * len(self.problem["op_types"]))


if __name__ == "__main__":
    unittest.main()
