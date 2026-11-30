import hashlib
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from evaluator import Evaluator, MODEL_ID

from .families import SIZE_TIERS, generate_problem
from .hardware import HELD_OUT_PRESSURE, PRESSURE_LIMIT, SEEN_PRESSURE, memory_pressure

ROOT = Path(__file__).resolve().parents[1]
TRAINING_FAMILIES = ("residual_mlp", "gated_mlp", "fanout", "mixed")
TRANSFER_FAMILIES = ("attention", "pointwise_dag")
SPLIT_FAMILIES = dict(train=TRAINING_FAMILIES, validation=TRAINING_FAMILIES, test=TRAINING_FAMILIES,
                      transfer=TRANSFER_FAMILIES, hardware=TRAINING_FAMILIES)
HELD_OUT_HARDWARE_SPLITS = ("hardware",)
MAX_ATTEMPTS = 100
HARDWARE_FIELDS = ("fast_memory_capacity", "slow_memory_bandwidth")


def fingerprint(problem):
    graph = {key: value for key, value in problem.items() if key not in HARDWARE_FIELDS}
    encoded = json.dumps(graph, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def official_fingerprints():
    return {fingerprint(json.loads(path.read_text())) for path in (ROOT / "benchmarks").glob("*.json")}


def _rng(seed, split, index, attempt):
    digest = hashlib.sha256(f"{seed}/{split}/{index}/{attempt}".encode()).digest()
    return Random(int.from_bytes(digest[:8], "big"))


def _sample(seed, split, index, seen):
    families = SPLIT_FAMILIES[split]
    family = families[index % len(families)]
    low, high = SIZE_TIERS[(index // len(families)) % len(SIZE_TIERS)]
    held_out = split in HELD_OUT_HARDWARE_SPLITS
    for attempt in range(MAX_ATTEMPTS):
        rng = _rng(seed, split, index, attempt)
        problem = generate_problem(family, rng.randint(low, high), rng,
                                   HELD_OUT_PRESSURE if held_out else SEEN_PRESSURE)
        digest = fingerprint(problem)
        if digest not in seen and (memory_pressure(problem) > PRESSURE_LIMIT) == held_out:
            return family, problem, digest
    raise ValueError(f"{split}/{index}: no unique {family} graph after {MAX_ATTEMPTS} attempts")


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_dataset(output, seed, counts):
    if output.exists() or output.is_symlink():
        raise ValueError(f"output already exists: {output}")
    if set(counts) != set(SPLIT_FAMILIES):
        raise ValueError(f"split counts must cover exactly {sorted(SPLIT_FAMILIES)}")
    if any(count < 0 for count in counts.values()) or not sum(counts.values()):
        raise ValueError("split counts must be nonnegative and at least one must be positive")
    seen = official_fingerprints()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".synthetic-", dir=output.parent) as temporary:
        root = Path(temporary) / "dataset"
        root.mkdir()
        splits = {}
        for split, count in counts.items():
            (root / split).mkdir()
            rows = splits[split] = []
            for index in range(count):
                family, problem, digest = _sample(seed, split, index, seen)
                path = f"{split}/{index:05d}.json"
                try:
                    with Evaluator(problem) as evaluator:
                        baseline = evaluator.baseline()["evaluation"]["total_latency"]
                except (ValueError, RuntimeError) as error:
                    raise ValueError(f"{path}: {error}") from error
                seen.add(digest)
                _write_json(root / path, problem)
                rows.append(dict(path=path, family=family, operations=len(problem["op_types"]),
                                 graph_sha256=digest, baseline_latency=baseline))
        _write_json(root / "manifest.json", dict(
            seed=seed, evaluator=MODEL_ID, families=SPLIT_FAMILIES, held_out_hardware=HELD_OUT_HARDWARE_SPLITS,
            pressure_limit=PRESSURE_LIMIT, final_test="benchmarks/", splits=splits))
        root.rename(output)
