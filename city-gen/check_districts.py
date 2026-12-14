"""Generate all four 6 m reference regions, one at a time."""

import json
import resource

from citygen.districts import DistrictPlan
from citygen.geography import Geography, GeographyConfig
from citygen.infrastructure import Infrastructure
from citygen.regional import RegionalPlan


def check(seed):
    source = Infrastructure.generate(
        RegionalPlan.generate(Geography.generate(GeographyConfig(seed=seed)))
    )
    plan = DistrictPlan.generate(source)
    return dict(
        **plan.stats,
        queries=plan.benchmark(),
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )


if __name__ == "__main__":
    for seed in (7, 42, 73, 119):
        print(json.dumps(check(seed)), flush=True)
