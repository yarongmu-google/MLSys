import json
import math
from pathlib import Path
import unittest

from evaluator import Evaluator
from scheduling import (TILE_SCALES, apply, check_rules, decode, encode, initial_state,
                        legal_actions)

FIXTURE = Path(__file__).resolve().parent / "fixtures/sample_graph.json"


class FixtureTests(unittest.TestCase):
    """The shared sample graph still replays to the same schedules and scores."""

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text())
        cls.problem = cls.fixture["problem"]
        cls.ev = Evaluator(cls.problem)

    @classmethod
    def tearDownClass(cls):
        cls.ev.close()

    def test_same_evaluator_catalog_and_baseline(self):
        config = self.ev.configuration
        for key in ("model_id", "problem_sha256"):
            self.assertEqual(config[key], self.fixture["evaluator"][key])
        self.assertEqual([list(t) for t in TILE_SCALES], self.fixture["tile_scales"])
        start = initial_state(self.ev)
        self.assertEqual(start.schedule, self.fixture["baseline"])
        self.assertEqual([encode(a) for a in legal_actions(self.problem, start)],
                         self.fixture["legal_actions_at_start"])

    def test_cases_replay(self):
        for case in self.fixture["cases"]:
            with self.subTest(case["name"]):
                state = initial_state(self.ev)
                for index in case["actions"]:
                    state = apply(self.problem, state, decode(index))
                self.assertEqual(state.schedule, case["schedule"])
                self.assertEqual(state.position, case["position"])
                self.assertEqual(check_rules(self.problem, state.schedule, self.fixture["baseline"]), [])
                result = self.ev.evaluate(state.schedule)
                expected = case["expected"]
                self.assertEqual(result["valid"], expected["valid"])
                self.assertEqual(result.get("code"), expected["code"])
                if expected["valid"]:
                    self.assertTrue(math.isclose(result["total_latency"], expected["total_latency"],
                                                 rel_tol=1e-9))


if __name__ == "__main__":
    unittest.main()
