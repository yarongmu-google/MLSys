import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.methods import METHODS, default
from experiments.run import load_config, run
from experiments.splits import RELEASED_BENCHMARKS, WITHHELD_BENCHMARKS, problems
from experiments.tables import render
from generator import write_dataset

COUNTS = dict(train=0, validation=0, test=4, transfer=4, hardware=4)


def halved(problem, cap, seed):
    result = default(problem, cap, seed)
    result["schedule"]["granularities"] = [[w, h, max(1, k // 2)] for w, h, k in result["schedule"]["granularities"]]
    return dict(result, calls=cap + 1)


def broken(problem, cap, seed):
    result = default(problem, cap, seed)
    result["schedule"]["subgraphs"].reverse()
    return result


class ExperimentTests(unittest.TestCase):
    def config(self, root, **overrides):
        config = dict(dataset=str(root / "dataset"), splits=["official", "test", "transfer", "hardware"], calls_per_op=20,
                      reference="M0", methods=[dict(name="M0", method="default", seeds=[0]),
                                               dict(name="halved", method="halved", seeds=[0, 1]),
                                               dict(name="broken", method="broken", seeds=[0])])
        path = root / "config.json"
        path.write_text(json.dumps(dict(config, **overrides)))
        return load_config(path)

    @patch.dict(METHODS, halved=halved, broken=broken)
    def test_rows_resume_and_tables(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_dataset(root / "dataset", 3, COUNTS)
            config = self.config(root)
            rows = run(config, root / "results")
            self.assertEqual(len(rows), (19 + 12) * 4)
            with (root / "results" / "results.jsonl").open("a") as stream:
                stream.write('{"split": "te')
            self.assertEqual(run(config, root / "results"), rows)
            self.assertEqual(run(self.config(root, methods=config["methods"][:1]), root / "results"),
                             [row for row in rows if row["method"] == "M0"])
            self.assertTrue(all(row["valid"] for row in rows if row["method"] != "broken"))
            self.assertFalse(any(row["valid"] for row in rows if row["method"] == "broken"))
            synthetic = [row for row in rows if row["split"] != "official"]
            self.assertTrue(all(row["held_out_hardware"] == (row["split"] == "hardware") for row in synthetic))
            self.assertEqual({row["path"] for row in rows if row["split"] == "official"},
                             {f"benchmarks/mlsys-2026-{n}.json" for n in WITHHELD_BENCHMARKS})
            self.assertEqual([path for path, _, _ in problems(root / "dataset", "released")],
                             [f"benchmarks/mlsys-2026-{n}.json" for n in RELEASED_BENCHMARKS])
            tables = render(rows, config)
            self.assertIn("| M0 | test | 4 | 1 | 100% | 1.000 |", tables)
            self.assertIn("| broken | test | 4 | 1 | 0% | — |", tables)
            self.assertRegex(tables, r"\| halved \| test \| 4 \| 2 \| 100% \| [\d.]+ \| [\d.–]+ \| \d+ \| 8 \|")

    def test_registered_methods_stay_within_cap_and_rules(self):
        from evaluator import Evaluator
        from scheduling import check_rules
        problem = json.loads(Path("tests/fixtures/sample_graph.json").read_text())["problem"]
        cap = 8 * len(problem["op_types"])
        with Evaluator(problem) as evaluator:
            baseline = evaluator.baseline()["schedule"]
        names = ["default", "random", "greedy"]
        try:
            import torch  # noqa: F401  (M4 needs the optional `rl` group)
            names.append("rl")
        except ImportError:
            pass
        for name in names:
            with self.subTest(method=name):
                result = METHODS[name](problem, cap, 0)
                self.assertLessEqual(result["calls"], cap)
                self.assertEqual(check_rules(problem, result["schedule"], baseline), [])
                with Evaluator(problem) as evaluator:
                    self.assertTrue(evaluator.evaluate(result["schedule"])["valid"])

    def test_upper_bound_uses_its_larger_cap_and_beats_the_methods(self):
        from scheduling import check_rules
        from evaluator import Evaluator
        problem = json.loads(Path("tests/fixtures/sample_graph.json").read_text())["problem"]
        cap = 8 * len(problem["op_types"])
        result = METHODS["upper_bound"](problem, cap, 0)
        self.assertLessEqual(result["calls"], 10 * cap)
        with Evaluator(problem) as evaluator:
            baseline = evaluator.baseline()["schedule"]
            latency = lambda r: evaluator.evaluate(r["schedule"])["total_latency"]
            self.assertEqual(check_rules(problem, result["schedule"], baseline), [])
            for name in ("default", "random", "greedy"):
                self.assertLessEqual(latency(result), latency(METHODS[name](problem, cap, 0)))

    @patch.dict(METHODS, halved=halved)
    def test_a_method_can_run_on_some_splits_only(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_dataset(root / "dataset", 3, COUNTS)
            config = self.config(root, methods=[dict(name="M0", method="default", seeds=[0]),
                                                dict(name="ref", method="halved", seeds=[0], splits=["official"])])
            rows = run(config, root / "results")
            self.assertEqual({row["split"] for row in rows if row["method"] == "ref"}, {"official"})
            self.assertEqual(sum(row["method"] == "ref" for row in rows), 19)
            self.assertEqual(sum(row["method"] == "M0" for row in rows), 19 + 12)
            with self.assertRaisesRegex(ValueError, "method splits"):
                self.config(root, methods=[dict(name="M0", method="default", seeds=[0], splits=["train"])])

    def test_training_and_tuning_splits_are_rejected(self):
        with TemporaryDirectory() as temporary:
            for split in ("train", "validation", "released"):
                with self.assertRaisesRegex(ValueError, split):
                    self.config(Path(temporary), splits=["test", split])


if __name__ == "__main__":
    unittest.main()
