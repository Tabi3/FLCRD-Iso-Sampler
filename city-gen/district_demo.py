"""Generate terraced districts from saved matching inputs or a new seed."""

import argparse
import json
import resource
from dataclasses import fields, replace
from pathlib import Path

from citygen.districts import DistrictConfig, DistrictPlan, load_infrastructure
from citygen.districts.atlas import reports, study
from citygen.geography import Geography, GeographyConfig
from citygen.infrastructure import Infrastructure
from citygen.regional import RegionalPlan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("region", "plan", "infrastructure"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument(
        "--reports", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--out", type=Path, default=Path("stage4"))
    for f in fields(DistrictConfig):
        parser.add_argument(
            "--" + f.name.replace("_", "-"),
            default=None if f.name == "seed" else f.default,
            type=f.type,
        )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run hybrid on the same terrain with the same station link budget as graph",
    )
    parser.add_argument(
        "--compact", action="store_true", help="Skip the large raster NPZ archive"
    )
    args = parser.parse_args()
    if args.compare and args.layout != "graph":
        parser.error("--compare needs --layout graph")
    paths = [args.region, args.plan, args.infrastructure]
    if all(paths):
        if args.out.resolve() in [p.resolve() for p in paths]:
            parser.error("Use a separate output directory")
        m = load_infrastructure(*paths)
    elif any(paths):
        parser.error("Supply all three stage directories or omit them all")
    else:
        g = Geography.generate(
            GeographyConfig(seed=7 if args.seed is None else args.seed)
        )
        m = Infrastructure.generate(RegionalPlan.generate(g))
    if args.seed is None:
        args.seed = m.plan.geography.config.seed
    config = DistrictConfig(
        **{f.name: getattr(args, f.name) for f in fields(DistrictConfig)}
    )
    p = DistrictPlan.generate(m, config)
    p.stats["queries"] = p.benchmark()
    p.export(args.out, include_npz=not args.compact)
    if args.compare:
        from citygen.districts.comparison import comparison

        previous = DistrictPlan.generate(
            m, replace(config, layout="hybrid", station_links=p.station_budget)
        )
        previous.stats["queries"] = previous.benchmark()
        comparison(previous, p, args.out / "comparison.png")
        (args.out / "hybrid.json").write_text(json.dumps(previous.stats, indent=2))
    if args.reports:
        reports(p, args.out / "atlas")
        study(p, args.out / "atlas")
    p.stats["peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    result = json.dumps(p.stats, indent=2)
    (args.out / "stats.json").write_text(result)
    print(result)


if __name__ == "__main__":
    main()
