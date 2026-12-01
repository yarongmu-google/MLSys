import json
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluator import Evaluator
from generator import FAMILIES, SIZE_TIERS, SPLIT_FAMILIES, generate_problem, write_dataset
from generator.dataset import HELD_OUT_HARDWARE_SPLITS, fingerprint, official_fingerprints
from generator.hardware import PRESSURE_LIMIT, memory_pressure

ROOT = Path(__file__).resolve().parents[1]
COUNTS = dict(train=24, validation=8, test=8, transfer=12, hardware=8)


def files(root):
    return {p.relative_to(root): p.read_bytes() for p in sorted(root.rglob("*.json"))}


class GeneratorTests(unittest.TestCase):
    def test_every_family_builds_evaluable_graphs_at_every_size(self):
        for family in FAMILIES:
            for low, high in SIZE_TIERS:
                with self.subTest(family=family, tier=(low, high)):
                    rng = Random(low)
                    problem = generate_problem(family, rng.randint(low, high), rng)
                    self.assertTrue(all(x % 128 == 0 for x in problem["widths"] + problem["heights"]))
                    consumed = {t for sources in problem["inputs"] for t in sources}
                    produced = {t for outputs in problem["outputs"] for t in outputs}
                    self.assertEqual(consumed | produced, set(range(len(problem["widths"]))))
                    with Evaluator(problem) as evaluator:
                        self.assertTrue(evaluator.baseline()["evaluation"]["valid"])

    def test_cli_is_reproducible_and_keeps_splits_apart(self):
        with TemporaryDirectory() as temporary:
            outputs = [Path(temporary) / name for name in ("first", "second")]
            for output in outputs:
                subprocess.run([sys.executable, "-m", "generator", "--output", str(output), "--seed", "7",
                                *(f"--{split}={count}" for split, count in COUNTS.items())],
                               cwd=ROOT, check=True, capture_output=True)
            self.assertEqual(files(outputs[0]), files(outputs[1]))
            manifest = json.loads((outputs[0] / "manifest.json").read_text())
            rows = [row for split in manifest["splits"].values() for row in split]
            self.assertEqual(len(rows), sum(COUNTS.values()))
            self.assertEqual(len({row["graph_sha256"] for row in rows}), len(rows))
            self.assertFalse({row["graph_sha256"] for row in rows} & official_fingerprints())
            for split, split_rows in manifest["splits"].items():
                self.assertEqual({row["family"] for row in split_rows}, set(SPLIT_FAMILIES[split]))
                for row in split_rows:
                    problem = json.loads((outputs[0] / row["path"]).read_text())
                    self.assertEqual(fingerprint(problem), row["graph_sha256"])
                    self.assertEqual(memory_pressure(problem) > PRESSURE_LIMIT, split in HELD_OUT_HARDWARE_SPLITS)

    def test_failed_validation_publishes_nothing(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "dataset"
            with patch.object(Evaluator, "baseline", side_effect=RuntimeError("forced failure")):
                with self.assertRaisesRegex(ValueError, "forced failure"):
                    write_dataset(output, 1, COUNTS)
            self.assertEqual(list(Path(temporary).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
