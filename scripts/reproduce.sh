#!/usr/bin/env bash
# Reproduce the main results table with one command:
#
#     bash scripts/reproduce.sh                 # full run into build/results (about 3 hours on one core)
#     bash scripts/reproduce.sh docs/results/main   # re-render the committed table from the committed rows (seconds)
#
# Steps: build the pinned evaluator backend, generate the frozen synthetic dataset (seed 4930),
# run every method in experiments/main.json on the held-out splits, and write
# <output>/results.jsonl and <output>/tables.md. The runner resumes, so rows already in
# <output>/results.jsonl are kept and only missing ones are run.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
output="${1:-build/results}"

case "$(uname -s)" in Darwin) suffix=dylib ;; *) suffix=so ;; esac
if [[ ! -f "build/evaluator/libevaluator_backend.$suffix" ]]; then
    python3 scripts/setup_vnrc.py --backend-only
fi
if [[ ! -f build/synthetic/manifest.json ]]; then
    uv run python -m generator --output build/synthetic
fi
uv run --group rl python -m experiments --config experiments/main.json --output "$output"
