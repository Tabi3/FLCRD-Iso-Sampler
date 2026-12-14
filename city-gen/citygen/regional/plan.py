from time import perf_counter

import numpy as np
from scipy.sparse import csgraph

from .config import RegionalConfig
from .growth import grading, reserve
from .land import environment
from .movement import solve
from .network import choose, lattice, marine_approaches


class RegionalPlan:
    @classmethod
    def generate(cls, geography, config=None):
        t = perf_counter()
        self = cls()
        self.geography = geography
        self.config = c = config or RegionalConfig(seed=geography.config.seed)
        self.layers, self.canals = environment(geography, c)
        a = self.layers
        G, main, sites = lattice(a)
        self.terrain_graph = G
        self.nodes, self.k, d, p = choose(a, c, G, main, sites)
        reserve(a, self.nodes, self.k, c)
        self.routes, self.graph, self.od, stats = solve(a, c, self.nodes, self.k, d, p)
        self.approaches = marine_approaches(a, self.nodes)
        grading(a, c, self.routes)
        # Keep the external road reservation even when an exit is shared with rail.
        from .network import raster_routes

        a["highway_reserve"] = (
            raster_routes(
                [r for r in self.routes if r["mode"] in ("highway", "intercity")],
                len(a["urban"]),
            )
            > 0
        )
        a["corridor"] = raster_routes(self.routes, len(a["urban"])) > 0
        gates = (
            d[self.k :].min(axis=0).reshape(main.shape)
            if len(self.nodes) > self.k
            else None
        )
        if gates is not None:
            a["gateway_access"] = (
                np.exp(-gates / 3500).repeat(2, 0).repeat(2, 1).astype("f")
            )
        self.times, self.prev = csgraph.shortest_path(
            self.graph, return_predecessors=True
        )
        self.origin = geography.default_window()
        self.validate()
        self.stats = dict(
            stats,
            seed=c.seed,
            centers=self.k,
            gateways=len(self.nodes) - self.k,
            agglomerations=int(a["agglomeration"].max()),
            services=len(self.routes),
            crossings=len(
                {
                    tuple(sorted(r["cells"][j : j + 2]))
                    for r in self.routes
                    for j in r["crossings"]
                }
            ),
            canals=len(self.canals),
            eligible_km2=float(a["eligible"].sum() * 0.000576),
            urban_km2=float(a["urban"].sum() * 0.000576),
            coverage=float(a["urban"].sum() / a["eligible"].sum()),
            central_share=float(a["central"].sum() / a["urban"].sum()),
            cut_m3=float(a["cut"].sum() * 576),
            fill_m3=float(a["fill"].sum() * 576),
            planning_s=perf_counter() - t,
        )
        for v in a.values():
            v.flags.writeable = False
        return self

    def path(self, i, j):
        from .network import path

        if not (0 <= i < len(self.nodes) and 0 <= j < len(self.nodes)):
            raise IndexError("Unknown regional node")
        return float(self.times[i, j]), path(self.prev[i], i, j)

    def validate(self):
        a = self.layers
        if (a["urban"] & ~a["eligible"]).any():
            raise ValueError("Ineligible development")
        if np.any(a["corridor"] & (a["protected"] | a["ocean"] | a["lake"])):
            raise ValueError("Protected corridor")
        if np.any(
            a["corridor"] & (a["river"] | a["margin"] | a["canal"]) & ~a["bridge"]
        ):
            raise ValueError("Unapproved crossing")
        if np.any(a["marine_lane"] & (~a["navigable"] | a["preserve"])):
            raise ValueError("Invalid marine approach")
        if np.any(a["canal"] & (a["protected"] | a["wetland"] | a["ocean"])):
            raise ValueError("Invalid canal")
        if not np.isfinite(self.times).all() or not np.allclose(self.od.sum((1, 2)), 1):
            raise ValueError("Service or demand failure")
        if not all(np.isfinite(v).all() for v in a.values()):
            raise ValueError("Invalid regional layer")

    def export(self, path):
        from .export import export

        export(self, path)

    def sample(self, key, x=None, y=None, size_m=None, resolution_m=1.5):
        """Sample a regional reservation, retaining per-cell units and global IDs."""
        size = self.geography.config.size_m
        if size_m is None:
            size_m = size / 4
        if x is None and y is None:
            x, y = self.origin
        if (
            x is None
            or y is None
            or min(x, y) < 0
            or max(x, y) + size_m > size
            or resolution_m <= 0
            or size_m <= 0
            or size_m % resolution_m
        ):
            raise ValueError("Invalid regional window")
        u = (np.arange(round(size_m / resolution_m)) + 0.5) * resolution_m
        return self.layers[key][
            np.ix_(((size - y - u[::-1]) / 24).astype(int), ((x + u) / 24).astype(int))
        ]

    def benchmark(self, count=1000):
        rng = np.random.default_rng([self.config.seed, 417])
        samples = []
        for i, j in rng.integers(0, len(self.nodes), size=(count, 2)):
            start = perf_counter()
            self.path(int(i), int(j))
            samples.append(1000 * (perf_counter() - start))
        return {
            "queries": count,
            "median_ms": float(np.median(samples)),
            "p95_ms": float(np.percentile(samples, 95)),
        }
