import json
from pathlib import Path
import unittest

from evaluator import Evaluator
from experiments.methods import METHODS
from scheduling import CountedEvaluator, default_cap
from scheduling.beam import beam_search, original_settings

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests/fixtures/sample_graph.json").read_text())

# Example 3 of the contest problem (docs/contest/PROBLEM.md): a diamond of three pointwise ops.
EXAMPLE3 = dict(widths=[128] * 4, heights=[128] * 4, inputs=[[0], [1], [1, 2]], outputs=[[1], [2], [3]],
                base_costs=[1500] * 3, op_types=["Pointwise"] * 3, fast_memory_capacity=50000,
                slow_memory_bandwidth=10, native_granularity=[128, 128])
# Two independent pointwise chains, 0 -> 2 and 1 -> 3; topological order 0, 1, 2, 3.
TWO_CHAINS = dict(widths=[128] * 6, heights=[128] * 6, inputs=[[0], [2], [1], [3]], outputs=[[1], [3], [4], [5]],
                  base_costs=[100] * 4, op_types=["Pointwise"] * 4, fast_memory_capacity=50000,
                  slow_memory_bandwidth=10, native_granularity=[128, 128])
# One pointwise op whose 256 x 256 output makes a 2 x 2 grid of native tiles.
GRID = dict(widths=[256, 256], heights=[256, 256], inputs=[[0]], outputs=[[1]], base_costs=[100],
            op_types=["Pointwise"], fast_memory_capacity=50000, slow_memory_bandwidth=10,
            native_granularity=[128, 128])

# A MatMul followed by two pointwise ops: 0 = MatMul(t0, t1) -> t2, 1 = op(t2) -> t3, 2 = op(t3) -> t4.
MATMUL_CHAIN = dict(widths=[128] * 5, heights=[128] * 5, inputs=[[0, 1], [2], [3]], outputs=[[2], [3], [4]],
                    base_costs=[100, 10, 10], op_types=["MatMul", "Pointwise", "Pointwise"],
                    fast_memory_capacity=70000, slow_memory_bandwidth=10, native_granularity=[128, 128])


def schedule(groups, retain, tiles=None, **extra):
    return dict(subgraphs=groups, granularities=tiles or [[128, 128, 1]] * len(groups),
                tensors_to_retain=retain, **extra)


class Spy:
    """Counts every evaluate() that reaches the real evaluator."""

    def __init__(self, evaluator):
        self.evaluator, self.evaluations = evaluator, 0

    def baseline(self):
        return self.evaluator.baseline()

    def evaluate(self, schedule):
        self.evaluations += 1
        return self.evaluator.evaluate(schedule)


class EvaluatorFeatureTests(unittest.TestCase):
    """Which of the winner's schedule features our evaluator accepts (#24)."""

    def test_retention_and_recomputation_match_the_contest_example(self):
        with Evaluator(EXAMPLE3) as ev:
            for groups, retain, total in (([[0], [1], [2]], [[], [], []], 11468.8),   # A: spilling
                                          ([[0, 1], [0, 2]], [[2], []], 6276.8),      # B: recomputation
                                          ([[0], [1, 2]], [[1], []], 4638.4)):        # C: retention
                with self.subTest(groups=groups):
                    result = ev.evaluate(schedule(groups, retain))
                    self.assertTrue(result["valid"])
                    self.assertAlmostEqual(result["total_latency"], total, places=6)

    def test_a_tensor_consumed_inside_its_subgraph_is_not_written(self):
        # The winner's code would write Tensor1 (op 2 still needs it); the contest
        # and our evaluator keep it ephemeral, so op 2 cannot load it.
        with Evaluator(EXAMPLE3) as ev:
            result = ev.evaluate(schedule([[0, 1], [2]], [[], []]))
        self.assertEqual((result["code"], result["step"]), ("unavailable_tensor", 1))

    def test_groups_need_not_be_adjacent_in_topological_order(self):
        with Evaluator(TWO_CHAINS) as ev:
            self.assertTrue(ev.evaluate(schedule([[0, 2], [1, 3]], [[], []]))["valid"])

    def test_snake_order_needs_allow_snake(self):
        snake = schedule([[0]], [[]], traversal_orders=[[0, 1, 3, 2]])
        with Evaluator(GRID) as ev:
            self.assertEqual(ev.evaluate(snake)["code"], "unsupported_traversal")
        with Evaluator(GRID, allow_snake=True) as ev:
            self.assertTrue(ev.evaluate(snake)["valid"])


class BeamTests(unittest.TestCase):
    def setUp(self):
        self.problem = FIXTURE["problem"]
        self.ev = Evaluator(self.problem)
        self.addCleanup(self.ev.close)

    def run_beam(self, cap=10**9, **settings):
        result = beam_search(self.problem, CountedEvaluator(self.ev, cap), **settings)
        fresh = self.ev.evaluate(result["schedule"])
        self.assertTrue(fresh["valid"])
        self.assertAlmostEqual(fresh["total_latency"], result["latency"], delta=1e-9 * result["latency"])
        self.assertLessEqual(result["latency"], result["baseline_latency"])
        self.assertLessEqual(result["calls"], result["cap"])
        return result

    def test_uncapped_reaches_the_fixture_optimum(self):
        result = self.run_beam()
        optimum = next(c for c in FIXTURE["cases"] if c["name"] == "optimum")["expected"]["total_latency"]
        self.assertAlmostEqual(result["latency"], optimum)
        self.assertTrue(result["finished"])
        self.assertEqual(result["beam_latency"], result["latency"])
        self.assertEqual(result["completion_failures"], 0)

    def test_every_evaluation_goes_through_the_counter(self):
        self.ev.baseline()
        spy = Spy(self.ev)
        counter = CountedEvaluator(spy, 10**9)
        result = beam_search(self.problem, counter)
        self.assertEqual(spy.evaluations, result["calls"])
        self.assertGreater(result["invalid"], 0)       # infeasible tiles are charged too

    def test_cap_stops_the_search_with_the_best_valid_schedule(self):
        full = self.run_beam()
        previous = full["baseline_latency"]
        for cap in range(full["calls"]):
            with self.subTest(cap=cap):
                result = self.run_beam(cap=cap)
                self.assertEqual(result["calls"], cap)
                self.assertTrue(result["stopped_by_cap"])
                self.assertFalse(result["finished"])
                self.assertLessEqual(result["latency"], previous)   # more budget never hurts
                previous = result["latency"]
        zero = self.run_beam(cap=0)
        self.assertEqual(zero["latency"], zero["baseline_latency"])

    def test_small_beam_uses_fewer_calls(self):
        full = self.run_beam()
        small = self.run_beam(beam_width=1, candidate_limit=1)
        self.assertLess(small["calls"], full["calls"])
        self.assertEqual(small["settings"]["beam_width"], 1)

    def test_contest_example_3(self):
        with Evaluator(EXAMPLE3) as ev:
            result = beam_search(EXAMPLE3, CountedEvaluator(ev, 10**9))
            self.assertTrue(ev.evaluate(result["schedule"])["valid"])
        self.assertLess(result["latency"], 4638.4)    # beats the example's best strategy (C)
        self.assertEqual(result["schedule"]["subgraphs"], [[0, 1, 2]])

    def test_matmul_chains_are_off_by_default(self):
        with Evaluator(MATMUL_CHAIN) as ev:
            # Without retention, the only way to keep t2 out of slow memory is to fuse the MatMul.
            plain = beam_search(MATMUL_CHAIN, CountedEvaluator(ev, 10**9), max_retained_outputs=0)
            chained = beam_search(MATMUL_CHAIN, CountedEvaluator(ev, 10**9), max_retained_outputs=0,
                                  matmul_chains=True)
            self.assertTrue(ev.evaluate(chained["schedule"])["valid"])
        self.assertEqual(plain["matmul_groups"], 0)
        self.assertFalse(plain["settings"]["matmul_chains"])
        self.assertEqual(chained["matmul_groups"], 1)
        self.assertEqual(chained["schedule"]["subgraphs"], [[0, 1, 2]])
        self.assertLess(chained["latency"], plain["latency"])

    def test_matmul_chains_stay_under_the_cap(self):
        cap = default_cap(self.problem)
        result = self.run_beam(cap=cap, beam_width=1, candidate_limit=1, matmul_chains=True)
        self.assertTrue(result["settings"]["matmul_chains"])
        with self.assertRaises(ValueError):
            beam_search(self.problem, CountedEvaluator(self.ev, 10), matmul_chains="yes")

    def test_original_settings_follow_graph_size(self):
        self.assertEqual(original_settings(50)["beam_width"], 8)
        self.assertEqual((original_settings(51)["beam_width"], original_settings(51)["max_candidate_ops"]), (4, 5))
        big = original_settings(81)
        self.assertEqual((big["beam_width"], big["max_recompute_depth"], big["max_retained_outputs"]), (5, 1, 1))

    def test_rejects_bad_settings(self):
        counter = CountedEvaluator(self.ev, 10)
        for settings in (dict(beam_width=0), dict(candidate_limit=-1), dict(nonsense=3), dict(traversal="zigzag")):
            with self.subTest(**settings), self.assertRaises(ValueError):
                beam_search(self.problem, counter, **settings)

    def test_runner_method(self):
        cap = default_cap(self.problem)
        result = METHODS["beam"](self.problem, cap, 0, beam_width=1, candidate_limit=2)
        self.assertLessEqual(result["calls"], cap)
        self.assertTrue(self.ev.evaluate(result["schedule"])["valid"])
        reference = METHODS["beam"](self.problem, 1, 0, uncapped=True)
        self.assertGreater(reference["calls"], 1)       # the reference row ignores the cap


if __name__ == "__main__":
    unittest.main()
