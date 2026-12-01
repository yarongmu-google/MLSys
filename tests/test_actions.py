import copy
import json
import random
from pathlib import Path
import unittest

from evaluator import Evaluator
from scheduling import (FUSE, KEEP, RETILE, TILE_SCALES, Action, apply, check_rules, decode, encode,
                        initial_state, legal_actions, num_actions, tile_for)

ROOT = Path(__file__).resolve().parents[1]


def chain():
    return dict(widths=[128] * 3, heights=[128] * 3, inputs=[[0], [1]], outputs=[[1], [2]],
                base_costs=[1000, 100], op_types=["Pointwise"] * 2,
                fast_memory_capacity=100000, slow_memory_bandwidth=10,
                native_granularity=[128, 128])


class ActionTests(unittest.TestCase):
    def setUp(self):
        self.problem = chain()
        self.ev = Evaluator(self.problem)
        self.addCleanup(self.ev.close)

    def test_encoding_round_trips(self):
        for i in range(num_actions()):
            self.assertEqual(encode(decode(i)), i)
        self.assertEqual(decode(0), Action(KEEP))

    def test_all_keep_reproduces_baseline(self):
        state = initial_state(self.ev)
        while not state.done:
            state = apply(self.problem, state, Action(KEEP))
        result = self.ev.evaluate(state.schedule)
        self.assertEqual(result["total_latency"], self.ev.baseline()["evaluation"]["total_latency"])

    def test_fuse_stays_and_is_valid(self):
        state = initial_state(self.ev)
        self.assertIn(Action(FUSE, 0), legal_actions(self.problem, state))
        fused = apply(self.problem, state, Action(FUSE, 0))
        self.assertEqual(fused.schedule["subgraphs"], [[0, 1]])
        self.assertEqual(fused.position, 0)
        self.assertEqual(len(state.schedule["subgraphs"]), 2)  # original untouched
        self.assertTrue(self.ev.evaluate(fused.schedule)["valid"])
        # Last group: no fuse moves remain.
        self.assertNotIn(FUSE, {a.kind for a in legal_actions(self.problem, fused)})

    def test_retile_moves_forward(self):
        state = apply(self.problem, initial_state(self.ev), Action(RETILE, 4))
        self.assertEqual(state.position, 1)
        self.assertEqual(state.schedule["granularities"][0], [128, 32, 1])

    def test_prologue_fusion_rejected_when_inner_exceeds_native(self):
        # A Pointwise op feeds a MatMul whose inner size 512 exceeds native 128.
        problem = dict(widths=[512] * 4, heights=[512] * 4, inputs=[[0], [1, 2]],
                       outputs=[[1], [3]], base_costs=[100, 1000],
                       op_types=["Pointwise", "MatMul"], fast_memory_capacity=100000,
                       slow_memory_bandwidth=10, native_granularity=[128, 128])
        with Evaluator(problem) as ev:
            state = initial_state(ev)
            self.assertNotIn(FUSE, {a.kind for a in legal_actions(problem, state)})
            # The evaluator agrees: every catalog tile fails for the fused group.
            for t in range(len(TILE_SCALES)):
                merged = dict(subgraphs=[[0, 1]], tensors_to_retain=[[]],
                              granularities=[tile_for(problem, [0, 1], t)])
                self.assertFalse(ev.evaluate(merged)["valid"])

    def test_benchmark_legal_moves_pass_structure(self):
        problem = json.loads((ROOT / "benchmarks/mlsys-2026-1.json").read_text())
        with Evaluator(problem) as ev:
            state = initial_state(ev)
            while not state.done:
                for action in legal_actions(problem, state):
                    code = ev.evaluate(apply(problem, state, action).schedule).get("code")
                    # Tile rules (invalid_tiling) and memory (out_of_memory) are
                    # left to the scored evaluator; structural ones are not.
                    self.assertNotIn(code, ("unavailable_tensor", "unsupported_subgraph",
                                            "incomplete_coverage", "missing_graph_output"), action)
                state = apply(problem, state, Action(KEEP))

    def test_random_walks_follow_fixed_rules(self):
        problem = json.loads((ROOT / "benchmarks/mlsys-2026-5.json").read_text())
        with Evaluator(problem) as ev:
            start = initial_state(ev)
            self.assertEqual(check_rules(problem, start.schedule, start.schedule), [])
            for seed in range(5):
                rng, state = random.Random(seed), start
                while not state.done:
                    state = apply(problem, state, rng.choice(legal_actions(problem, state)))
                self.assertEqual(check_rules(problem, state.schedule, start.schedule), [])

    def test_rule_violations_are_reported(self):
        base = initial_state(self.ev).schedule
        def broken(**changes):
            schedule = copy.deepcopy(base)
            schedule.update(changes)
            return check_rules(self.problem, schedule, base)
        self.assertIn("rule 1", broken(subgraphs=[[1], [0]])[0])           # reordered
        self.assertIn("rule 1", broken(subgraphs=[[0], [0, 1]],
                                       granularities=[[128, 128, 1]] * 2,
                                       tensors_to_retain=[[], []])[0])     # recomputed
        self.assertIn("rule 2", broken(traversal_orders=[[0], None])[0])
        self.assertIn("rule 3", broken(tensors_to_retain=[[1], []])[0])
        self.assertIn("rule 4", broken(granularities=[[32, 32, 1], [128, 128, 1]])[0])


if __name__ == "__main__":
    unittest.main()
