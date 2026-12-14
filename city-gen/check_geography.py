"""Exercise regional geography independently of the urban generator."""

import json
import sys
import time

from citygen.geography.analysis import physical
from citygen.geography.config import GeographyConfig
from citygen.geography.validation import validate

if __name__ == "__main__":
    for seed in [7, 42, 73, 119] + list(range(7)) + list(range(8, 17)):
        c = GeographyConfig(
            seed=seed, resolution_m=int(sys.argv[1]) if len(sys.argv) > 1 else 24
        )
        t = time.perf_counter()
        a, stats = physical(c)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    step=c.resolution_m,
                    **stats,
                    **validate(a, c),
                    seconds=time.perf_counter() - t,
                )
            ),
            flush=True,
        )
        del a
