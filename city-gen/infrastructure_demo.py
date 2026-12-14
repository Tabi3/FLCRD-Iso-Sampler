"""Build Stage 3 directly or from a matching pair of Stage 1 and Stage 2 exports."""

import argparse
import json
import resource
import time
from dataclasses import fields
from pathlib import Path

import numpy as np

from citygen.geography import Geography, GeographyConfig
from citygen.infrastructure import Infrastructure, InfrastructureConfig, load_plan
from citygen.infrastructure.atlas import reports
from citygen.regional import RegionalPlan


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--region", type=Path)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", type=Path, default=Path("stage3"))
    ap.add_argument("--reports", action=argparse.BooleanOptionalAction, default=True)
    for f in fields(InfrastructureConfig):
        ap.add_argument("--" + f.name.replace("_", "-"), type=float, default=f.default)
    args = ap.parse_args()
    if args.region and args.plan:
        if args.seed is not None:
            ap.error("The saved region already defines the seed")
        if args.out.resolve() in (args.region.resolve(), args.plan.resolve()):
            ap.error("Use an independent output directory")
        plan = load_plan(args.region, args.plan)
    elif args.region or args.plan:
        ap.error("Supply --region and --plan together")
    else:
        plan = RegionalPlan.generate(
            Geography.generate(
                GeographyConfig(seed=args.seed if args.seed is not None else 7)
            )
        )
    c = InfrastructureConfig(
        **{f.name: getattr(args, f.name) for f in fields(InfrastructureConfig)}
    )
    model = Infrastructure.generate(plan, c)
    rng = np.random.default_rng(plan.geography.config.seed)
    elapsed = []
    for i, j in rng.integers(len(plan.nodes), size=(1000, 2)):
        t = time.perf_counter()
        model.path(i, j)
        elapsed.append((time.perf_counter() - t) * 1000)
    model.stats["cached_hub_queries"] = {
        "count": len(elapsed),
        "median_ms": float(np.median(elapsed)),
        "p95_ms": float(np.percentile(elapsed, 95)),
    }
    model.export(args.out)
    if args.reports:
        reports(model, args.out / "atlas")
    model.stats["peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    result = json.dumps(model.stats, indent=2)
    (args.out / "stats.json").write_text(result)
    print(result)


if __name__ == "__main__":
    main()
