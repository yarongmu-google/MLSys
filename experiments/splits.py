import json
from pathlib import Path

from generator.dataset import ROOT

RELEASED = "released"
OFFICIAL = "official"
RELEASED_BENCHMARKS = (1, 5, 9, 13, 17)
WITHHELD_BENCHMARKS = tuple(n for n in range(1, 25) if n not in RELEASED_BENCHMARKS)
TRAINING_SPLITS = ("train", "validation", RELEASED)


def problems(dataset, split):
    """Yield (path, family, problem) for a synthetic split, the released benchmarks or the withheld ones."""
    if split in (RELEASED, OFFICIAL):
        for number in RELEASED_BENCHMARKS if split == RELEASED else WITHHELD_BENCHMARKS:
            path = f"benchmarks/mlsys-2026-{number}.json"
            yield path, split, json.loads((ROOT / path).read_text())
        return
    dataset = Path(dataset)
    manifest = json.loads((dataset / "manifest.json").read_text())
    for entry in manifest["splits"][split]:
        yield entry["path"], entry["family"], json.loads((dataset / entry["path"]).read_text())
