import argparse
from pathlib import Path

from .dataset import write_dataset

DEFAULT_COUNTS = dict(train=800, validation=100, test=100, transfer=100, hardware=100)


def main():
    parser = argparse.ArgumentParser(description="Generate evaluator-validated synthetic scheduling graphs.")
    parser.add_argument("--output", type=Path, required=True, help="new dataset directory")
    parser.add_argument("--seed", type=int, default=4930)
    for split, default in DEFAULT_COUNTS.items():
        parser.add_argument(f"--{split}", type=int, default=default, help=f"graph count (default: {default})")
    args = parser.parse_args()
    counts = {split: getattr(args, split) for split in DEFAULT_COUNTS}
    try:
        write_dataset(args.output, args.seed, counts)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Wrote {sum(counts.values())} graphs to {args.output}")


if __name__ == "__main__":
    main()
