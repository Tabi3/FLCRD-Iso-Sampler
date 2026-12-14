"""Create a Stage 2 regional master plan from generated or saved geography."""

import argparse
import json
import resource
from dataclasses import fields
from pathlib import Path

from citygen.geography import Geography, GeographyConfig
from citygen.regional import RegionalConfig, RegionalPlan, load_region
from citygen.regional.atlas import comparison, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", type=Path, help="Stage 1 regional export directory")
    parser.add_argument("--out", type=Path, default=Path("stage2"))
    parser.add_argument("--resolution-m", type=float, default=6)
    parser.add_argument(
        "--reports", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--compare", action="store_true")
    for f in fields(RegionalConfig):
        parser.add_argument(
            "--" + f.name.replace("_", "-"),
            type=int if f.name == "population" else f.type,
            default=None if f.name == "seed" else f.default,
        )
    args = parser.parse_args()
    dest = args.out
    if args.region:
        if args.region.resolve() == dest.resolve():
            parser.error("Choose an output directory separate from Stage 1")
        g = load_region(args.region)
    else:
        g = Geography.generate(
            GeographyConfig(
                seed=args.seed if args.seed is not None else 7,
                resolution_m=args.resolution_m,
            )
        )
    if args.seed is None:
        args.seed = g.config.seed
    config = RegionalConfig(
        **{f.name: getattr(args, f.name) for f in fields(RegionalConfig)}
    )
    plan = RegionalPlan.generate(g, config)
    plan.stats["cached_routes"] = plan.benchmark()
    plan.export(dest)
    if args.reports:
        reports(plan, dest / "atlas")
    stats = plan.stats
    del g, plan
    if args.compare:
        comparison(
            (
                RegionalPlan.generate(
                    Geography.generate(
                        GeographyConfig(seed=s, resolution_m=args.resolution_m)
                    )
                )
                for s in [7, 42, 73, 119]
            ),
            dest / "atlas",
        )
    stats["peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (dest / "stats.json").write_text(json.dumps(stats, indent=2))
    print(
        json.dumps(
            {k: v for k, v in stats.items() if k not in ("network", "radial")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
