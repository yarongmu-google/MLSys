import json
from pathlib import Path
import unittest

from evaluator import Evaluator
from scheduling import CountedEvaluator, check_rules, default_cap, greedy, initial_state

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests/fixtures/sample_graph.json").read_text())


class GreedyTests(unittest.TestCase):
    def setUp(self):
        self.problem = FIXTURE["problem"]
        self.ev = Evaluator(self.problem)
        self.addCleanup(self.ev.close)
        self.baseline = initial_state(self.ev).schedule

    def run_greedy(self, cap=None, **kwargs):
        counter = CountedEvaluator(self.ev, default_cap(self.problem) if cap is None else cap)
        result = greedy(self.problem, counter, **kwargs)
        self.assertEqual(check_rules(self.problem, result["schedule"], self.baseline), [])
        self.assertLessEqual(result["calls"], result["cap"])
        # the returned schedule really has the returned latency
        self.assertEqual(self.ev.evaluate(result["schedule"])["total_latency"], result["latency"])
        return result

    def test_full_pass_finishes_and_improves(self):
        result = self.run_greedy()
        self.assertTrue(result["finished"])
        self.assertFalse(result["exhausted"])
        self.assertLess(result["ratio"], 1.0)

    def test_cap_stops_search_and_keeps_best_valid(self):
        full = self.run_greedy()
        for cap in range(full["calls"]):
            result = self.run_greedy(cap=cap)
            self.assertTrue(result["exhausted"])
            self.assertEqual(result["calls"], cap)
            self.assertLessEqual(result["ratio"], 1.0)
            if cap == 0:
                self.assertEqual(result["ratio"], 1.0)

    def test_shortlist_uses_fewer_calls(self):
        calls = [self.run_greedy(shortlist=k)["calls"] for k in (1, 3, 5)]
        self.assertLessEqual(calls[0], calls[1])
        self.assertLessEqual(calls[1], calls[2])
        self.assertEqual(self.run_greedy(shortlist=None)["calls"], calls[2])

    def test_gain_attribution_variants(self):
        n = len(self.problem["op_types"])
        tile_only = self.run_greedy(allowed={"keep", "retile"})
        self.assertEqual(len(tile_only["schedule"]["subgraphs"]), n)        # never fuses
        fuse_only = self.run_greedy(allowed={"keep", "fuse"}, trace=True)
        self.assertNotIn("retile", {s["move"] for s in fuse_only["trace"]})
        for i, group in enumerate(fuse_only["schedule"]["subgraphs"]):     # singletons keep baseline tiles
            if len(group) == 1:
                j = [g[0] for g in self.baseline["subgraphs"]].index(group[0])
                self.assertEqual(fuse_only["schedule"]["granularities"][i], self.baseline["granularities"][j])


if __name__ == "__main__":
    unittest.main()
