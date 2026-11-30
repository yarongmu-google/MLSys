import argparse
from pathlib import Path

from .run import load_config, run
from .tables import render


def main():
    parser = argparse.ArgumentParser(description="Run the scheduling comparison and regenerate the results tables.")
    parser.add_argument("--config", type=Path, default=Path("experiments/main.json"))
    parser.add_argument("--output", type=Path, default=Path("build/results"))
    args = parser.parse_args()
    config = load_config(args.config)
    rows = run(config, args.output)
    (args.output / "tables.md").write_text(render(rows, config), encoding="utf-8")
    print(f"{len(rows)} result rows; tables in {args.output / 'tables.md'}")


if __name__ == "__main__":
    main()
