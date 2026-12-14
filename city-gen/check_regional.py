"""Run the reference suite. Optional cache stores Stage 1 regions as SEED-STEP."""

import argparse
import json
import resource
from pathlib import Path

from citygen.geography import Geography, GeographyConfig
from citygen.regional import RegionalPlan, load_region


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    reference = [7, 42, 73, 119]
    for step, seeds in [
        (6, reference),
        (24, reference + list(range(7)) + list(range(8, 17))),
    ]:
        for seed in seeds:
            path = args.cache / f"{seed}-{step}" if args.cache else None
            g = (
                load_region(path)
                if path and path.exists()
                else Geography.generate(GeographyConfig(seed=seed, resolution_m=step))
            )
            assert g.config.seed == seed and g.config.resolution_m == step
            p = RegionalPlan.generate(g)
            print(
                json.dumps(
                    dict(
                        resolution=step,
                        **p.stats,
                        cached_routes=p.benchmark(),
                        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        / 1024,
                    )
                ),
                flush=True,
            )
            del g, p


if __name__ == "__main__":
    main()
