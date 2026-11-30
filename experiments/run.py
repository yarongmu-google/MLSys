import json
import time
from pathlib import Path

from evaluator import Evaluator, MODEL_ID
from generator.dataset import HELD_OUT_HARDWARE_SPLITS, TRAINING_FAMILIES
from generator.hardware import memory_pressure

from .methods import METHODS

SIZE_BUCKETS = ((20, "small"), (63, "medium"), (float("inf"), "large"))
TRAINING_SPLITS = ("train", "validation")


def load_config(path):
    config = json.loads(Path(path).read_text())
    if leaked := set(config["splits"]) & set(TRAINING_SPLITS):
        raise ValueError(f"experiments must not report on training or tuning splits: {sorted(leaked)}")
    if unknown := {m["method"] for m in config["methods"]} - set(METHODS):
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    if config["reference"] not in {m["name"] for m in config["methods"]}:
        raise ValueError(f"reference {config['reference']!r} is not a configured method")
    if empty := [m["name"] for m in config["methods"] if not m["seeds"]]:
        raise ValueError(f"methods without seeds: {empty}")
    return config


def _key(row):
    return row["split"], row["path"], row["method"], row["seed"]


def _read(results):
    if not results.exists():
        return []
    text = results.read_text()
    if not text.endswith("\n"):
        text = text[:text.rfind("\n") + 1]
        results.write_text(text)
    return [json.loads(line) for line in text.splitlines()]


def _run_one(problem, method, seed, cap):
    started = time.perf_counter()
    result = METHODS[method["method"]](problem, cap, seed, **method.get("settings", {}))
    wall = time.perf_counter() - started
    with Evaluator(problem) as evaluator:
        evaluation = evaluator.evaluate(result["schedule"])
    return dict(valid=evaluation["valid"], latency=evaluation["total_latency"], calls=result["calls"],
                wall_s=wall, error=evaluation.get("error"))


def run(config, output):
    dataset = Path(config["dataset"])
    manifest = json.loads((dataset / "manifest.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    results = output / "results.jsonl"
    done = {_key(row) for row in _read(results)}
    with results.open("a") as stream:
        for split in config["splits"]:
            for entry in manifest["splits"][split]:
                problem = json.loads((dataset / entry["path"]).read_text())
                operations = entry["operations"]
                cap = config["calls_per_op"] * operations
                for method in config["methods"]:
                    for seed in method["seeds"]:
                        row = dict(split=split, path=entry["path"], method=method["name"], seed=seed)
                        if _key(row) in done:
                            continue
                        row.update(
                            dataset_seed=manifest["seed"], evaluator=MODEL_ID, family=entry["family"],
                            seen_family=entry["family"] in TRAINING_FAMILIES,
                            held_out_hardware=split in HELD_OUT_HARDWARE_SPLITS, operations=operations,
                            size=next(name for limit, name in SIZE_BUCKETS if operations <= limit),
                            capacity=problem["fast_memory_capacity"], bandwidth=problem["slow_memory_bandwidth"],
                            pressure=memory_pressure(problem), baseline_latency=entry["baseline_latency"], cap=cap,
                            **_run_one(problem, method, seed, cap))
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        stream.flush()
    methods = {method["name"] for method in config["methods"]}
    return [row for row in _read(results) if row["method"] in methods and row["split"] in config["splits"]]
