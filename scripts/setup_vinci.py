"""Fetch and build the Track A winner's solver for the M5 sanity check (#24).

    python3 scripts/setup_vinci.py

Clones https://github.com/wenqi-deng/mlsys-2026-graph-scheduler (Team Vinci,
Apache License 2.0) at the pinned commit into external/vinci, then builds:
  external/vinci/build/mlsys              their binary: mlsys <problem.json> <out.json>
  external/vinci/build/libvinci_sim.so    scripts/vinci_sim.cpp + their sources, so
                                          scripts/run_beam.py can call their simulator
Needs Git and a C++20 compiler (CXX, default c++). M5 itself needs neither.
"""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/wenqi-deng/mlsys-2026-graph-scheduler.git"
REVISION = "dde1a9f"
SOURCE = ROOT / "external/vinci"
BUILD = SOURCE / "build"
LIBRARY = BUILD / ("libvinci_sim.dylib" if sys.platform == "darwin" else "libvinci_sim.so")
BINARY = BUILD / "mlsys"


def run(*args):
    subprocess.run(args, check=True, cwd=ROOT)


def main():
    if not SOURCE.exists():
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", URL, str(SOURCE))
        run("git", "-C", str(SOURCE), "checkout", "--detach", REVISION)
    head = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if not head.startswith(REVISION):
        raise SystemExit(f"Expected {REVISION}, found {head}; leaving the checkout untouched")
    sources = sorted((SOURCE / "source").glob("*.cpp"))
    compiler = os.environ.get("CXX", "c++")
    BUILD.mkdir(exist_ok=True)
    run(compiler, "-std=c++20", "-O2", *map(str, sources), "-o", str(BINARY))
    run(compiler, "-std=c++20", "-O2", "-fPIC", "-shared", f"-I{SOURCE / 'source'}",
        str(ROOT / "scripts/vinci_sim.cpp"), *(str(s) for s in sources if s.name != "main.cpp"),
        "-o", str(LIBRARY))
    print(f"Built {BINARY.relative_to(ROOT)} and {LIBRARY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
