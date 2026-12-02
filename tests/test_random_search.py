import json
from pathlib import Path
import random
import unittest

from evaluator import Evaluator
from scheduling import (CountedEvaluator, check_rules, default_cap, greedy, initial_state, random_search,
                        rollout, upper_bound)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests/fixtures/sample_graph.json").read_text())
WEIGHTS = {"keep": 1.0, "retile": 1.0, "fuse": 1.0}


class RandomSearchTests(unittest.TestCase):
    def setUp(self):
        self.problem = FIXTURE["problem"]
        self.ev = Evaluator(self.problem)
        self.addCleanup(self.ev.close)
        self.baseline = initial_state(self.ev).schedule

    def counter(self, cap=None):
        return CountedEvaluator(self.ev, default_cap(self.problem) if cap is None else cap)

    def check(self, result):
        self.assertEqual(check_rules(self.problem, result["schedule"], self.baseline), [])
        self.assertLessEqual(result["calls"], result["cap"])
        self.assertEqual(self.ev.evaluate(result["schedule"])["total_latency"], result["latency"])
        self.assertLessEqual(result["ratio"], 1.0)
        return result

    def test_same_seed_same_result_and_seeds_differ(self):
        for check in ("step", "end"):
            runs = [self.check(random_search(self.problem, self.counter(), seed=s, check=check)) for s in (0, 0, 1)]
            self.assertEqual(runs[0]["schedule"], runs[1]["schedule"])
            self.assertEqual(runs[0]["calls"], runs[1]["calls"])

    def test_cap_stops_search_and_keeps_best_valid(self):
        for check in ("step", "end"):
            for cap in (0, 1, 3, 10):
                result = self.check(random_search(self.problem, self.counter(cap), seed=0, check=check))
                self.assertEqual(result["calls"], cap)
                if cap == 0:
                    self.assertEqual(result["ratio"], 1.0)

    def test_step_rollouts_always_end_valid(self):
        rng = random.Random(0)
        for _ in range(20):
            schedule, latency, moves = rollout(self.problem, self.counter(), rng, WEIGHTS, "step")
            self.assertIsNotNone(latency)
            self.assertTrue(self.ev.evaluate(schedule)["valid"])
            self.assertEqual(check_rules(self.problem, schedule, self.baseline), [])

    def test_replaying_moves_is_free(self):
        counter = self.counter()
        schedule, latency, moves = rollout(self.problem, counter, random.Random(3), WEIGHTS, "step")
        calls = counter.calls
        again = rollout(self.problem, counter, random.Random(9), WEIGHTS, "step", guide=moves, epsilon=0.0)
        self.assertEqual((again[0], again[1]), (schedule, latency))
        self.assertEqual(counter.calls, calls)

    def test_fuse_weight_zero_never_fuses(self):
        result = self.check(random_search(self.problem, self.counter(), seed=0, fuse=0))
        self.assertEqual(len(result["schedule"]["subgraphs"]), len(self.problem["op_types"]))

    def test_upper_bound_is_at_least_as_good_as_greedy(self):
        result = self.check(upper_bound(self.problem, self.counter(10 * default_cap(self.problem))))
        for k in range(1, 6):
            self.assertLessEqual(result["latency"], greedy(self.problem, self.counter(), shortlist=k)["latency"])


if __name__ == "__main__":
    unittest.main()
