"""Download the same pinned embedding assets as the Ellie setup wizard."""

import argparse
import runpy
from pathlib import Path


def main() -> None:
    default_dest = (
        Path(__file__).resolve().parents[1] / "models" / "multilingual-e5-small"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=default_dest)
    args = parser.parse_args()
    dest = args.destination.resolve()
    assets = Path(__file__).resolve().parents[1] / "ellie" / "assets.py"
    runpy.run_path(str(assets))["fetch"](dest)
    print("Pinned local memory model and tokenizer verified.")


if __name__ == "__main__":
    main()
