"""Fit elevated decks to matching district and local exports."""

import argparse
import json
from dataclasses import fields
from pathlib import Path

from citygen.podium import DeckConfig, Podiums
from citygen.podium_export import export


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("districts", type=Path)
    parse.add_argument("local", type=Path)
    parse.add_argument("--out", type=Path, default=Path("stage6"))
    for f in fields(DeckConfig):
        parse.add_argument(
            "--" + f.name.replace("_", "-"), type=f.type, default=f.default
        )
    args = parse.parse_args()
    if args.out.resolve() in [args.local.resolve(), args.districts.resolve()]:
        parse.error("Use a separate output directory")
    config = DeckConfig(**{f.name: getattr(args, f.name) for f in fields(DeckConfig)})
    p = Podiums(args.districts, args.local, config).generate()
    print(json.dumps(export(p, args.out), indent=2))


if __name__ == "__main__":
    main()
