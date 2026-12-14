"""Generate a coastal region, one nested window and optional review plates."""

import argparse
import json
import resource
from dataclasses import fields
from pathlib import Path
from time import perf_counter

from citygen.geography import Geography, GeographyConfig
from citygen.geography.atlas import comparison, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in fields(GeographyConfig):
        kwargs = (
            {"action": argparse.BooleanOptionalAction}
            if field.type is bool
            else {"type": field.type}
        )
        parser.add_argument(
            "--" + field.name.replace("_", "-"), default=field.default, **kwargs
        )
    parser.add_argument("--out", type=Path, default=Path("stage1"))
    parser.add_argument("--origin", nargs=2, type=float, metavar=("EAST", "NORTH"))
    parser.add_argument("--detail-resolution-m", type=float)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument(
        "--reports", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()
    c = GeographyConfig(
        **{f.name: getattr(args, f.name) for f in fields(GeographyConfig)}
    )
    dest = args.out
    g = Geography.generate(c)
    metrics = {"region": g.stats}
    if args.benchmark:
        metrics["land"] = g.graph().benchmark(c.seed)
    start = perf_counter()
    g.export(dest / "region")
    metrics["region_export_s"] = perf_counter() - start
    d = g.window(
        *(args.origin or ()),
        size_m=c.size_m / 4,
        resolution_m=args.detail_resolution_m or c.resolution_m / 4,
    )
    metrics["detail"] = d.stats
    start = perf_counter()
    d.export(dest / "detail")
    metrics["detail_export_s"] = perf_counter() - start
    if args.reports:
        reports(g, d, dest / "atlas")
    del d, g
    if args.compare:
        (dest / "atlas").mkdir(exist_ok=True)
        comparison(
            (
                Geography.generate(GeographyConfig(seed=s, resolution_m=24))
                for s in (7, 42, 73, 119)
            ),
            dest / "atlas",
        )
    metrics["peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    result = json.dumps(metrics, indent=2)
    (dest / "benchmark.json").write_text(result)
    print(result)


if __name__ == "__main__":
    main()
