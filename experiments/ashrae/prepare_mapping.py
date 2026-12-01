"""Normalize a Phase 1+2 feature mapping for the energy interpreter."""

import argparse
import json
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    mapping = yaml.safe_load(args.input.read_text(encoding="utf-8-sig"))
    if not isinstance(mapping, list) or not mapping:
        raise ValueError("Expected a nonempty list of Phase 1+2 feature mapping blocks.")
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(mapping, destination, indent=2, allow_nan=False)
        destination.write("\n")


if __name__ == "__main__":
    main()
