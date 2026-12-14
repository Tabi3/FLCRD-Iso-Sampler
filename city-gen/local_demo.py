"""Add a local network to a Stage 4 directory or compact ZIP."""

import argparse
import json
from dataclasses import fields
from pathlib import Path

from citygen.local import LocalConfig, LocalPlan
from citygen.local_export import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("stage5"))
    for f in fields(LocalConfig):
        parser.add_argument(
            "--" + f.name.replace("_", "-"),
            type=f.type,
            default=None if f.name == "seed" else f.default,
        )
    args = parser.parse_args()
    if args.out.resolve() == args.source.resolve():
        parser.error("Use a separate output directory")
    plan = LocalPlan(args.source)
    if args.seed is None:
        args.seed = plan.c.seed
    plan.c = LocalConfig(**{f.name: getattr(args, f.name) for f in fields(LocalConfig)})
    plan.generate()
    export(plan, args.out)
    print(json.dumps(plan.stats, indent=2))


if __name__ == "__main__":
    main()
