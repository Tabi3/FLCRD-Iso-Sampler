"""Terrain, district and movement analysis in a single north-up coordinate frame."""

import time
from collections import Counter

import networkx as nx
import numpy as np
import shapely as sh
from scipy import ndimage as nd
from scipy.sparse.csgraph import dijkstra

from ..geography.hydrology import drain
from ..geography.validation import validate
from ..infrastructure.canals import audit
from .access import access
from .base import DistrictConfig
from .growth import optimize
from .mesh import districts, fit, shapes
from .plots import subdivide
from .quality import cell_quality, quality
from .roads import connect, earthworks, profiles, reserve_streets, street_lines
from .terrain import analysis, terraces


def environmental(m, a):
    g = m.plan.geography
    z = a["elevation"]
    hyd = drain(z, g.layers["ocean"], g.layers["rainfall"], 6, g.config.stream_area)
    stats = validate(
        {
            **hyd,
            "ocean": g.layers["ocean"],
            "elevation": z,
            "rainfall": g.layers["rainfall"],
            "wind_axis": g.layers["wind_axis"],
        },
        g.config,
    )
    a.update(hyd)
    a["pool_review"] = (hyd["conditioned"] - z > 0.35) & a["urban"] & ~a["water"]
    a["drainage_review"] = (
        (hyd["river"] | hyd["lake"])
        & (a["road"] | m.layers["surface"])
        & ~(a["underground"] | a["elevated"])
    )
    a["edge_drain"] = (
        nd.binary_dilation(a["retaining"])
        & (a["terrace_id"] > 0)
        & (nd.minimum_filter(z, 3) >= z - 0.25)
    )
    p = m.plan.layers
    # Terrain shelter upwind and downwind along the local cross-field axis.
    y, x = np.indices(p["axis"].shape)
    theta = np.radians(p["axis"])
    coarse = z.reshape(len(y), 4, len(y), 4).mean((1, 3))
    shield = np.zeros_like(coarse)
    for distance in (2, 5, 10, 20):
        for sign in (-1, 1):
            q = nd.map_coordinates(
                coarse,
                [
                    y - sign * distance * np.sin(theta),
                    x + sign * distance * np.cos(theta),
                ],
                order=1,
                mode="nearest",
            )
            shield = np.maximum(shield, (q - coarse) / (24 * distance))
    a["cooling"] = (p["breeze"] * np.exp(-2 * shield)).repeat(4, 0).repeat(4, 1)
    # Track each earlier crossing by its original 8-connected footprint.
    prior, _number = nd.label(m.layers["culvert_review"], np.ones((3, 3)))
    stats["prior_reviews"] = []
    for site, sl in enumerate(nd.find_objects(prior), 1):
        area = prior[sl] == site
        stats["prior_reviews"].append(
            {
                "site": site,
                "still_wet": bool((area & a["drainage_review"][sl]).any()),
                "candidate": bool((area & m.layers["culvert"][sl]).any()),
            }
        )
    stats.update(
        crossing_reviews=int(nd.label(a["drainage_review"], np.ones((3, 3)))[1]),
        previous_sites=int(nd.label(m.layers["culvert_review"], np.ones((3, 3)))[1]),
        plot_ponding_m2=int((a["pool_review"] & (a["plot_id"] > 0)).sum()) * 36,
        ponding_review_m2=int(a["pool_review"].sum()) * 36,
    )
    return stats


def mobility(model):
    g = model.graph
    a = model.layers
    m = model.infrastructure
    keys = list(g)
    ids = {k: i for i, k in enumerate(keys)}
    model.ids = ids
    model.cost = nx.to_scipy_sparse_array(
        g, nodelist=keys, weight="minutes", format="csr"
    )
    # A walking trip may use vertical links but cannot take a train or highway.
    walk = nx.subgraph_view(
        g, filter_edge=lambda u, v: "walk" in g[u][v] or g[u][v].get("section") == -1
    )
    destinations = [v for v in m.stations if v in g]
    minutes = (
        nx.multi_source_dijkstra_path_length(
            walk,
            destinations,
            weight=lambda u, v, attr: attr.get("walk", attr["minutes"]),
        )
        if destinations
        else {}
    )
    served = [b for b in model.terraces if b["served"]]
    access_time = np.full(int(a["terrace_id"].max()) + 1, -1, "f")
    for b in served:
        t = minutes.get(f"bench/{b['id']}", -1)
        b["station_minutes"] = t
        access_time[b["id"]] = t
    a["station_minutes"] = access_time[a["terrace_id"]]
    p = m.plan.layers
    pop = p["population"].repeat(4, 0).repeat(4, 1)
    bench_pop = pop[a["terrace_id"] > 0].sum(dtype=float)
    coverage = pop[(a["station_minutes"] >= 0) & (a["station_minutes"] <= 15)].sum(
        dtype=float
    )
    baseline_coverage = coverage
    if destinations and any("access_gain" in link for link in model.links):
        ordinary = nx.subgraph_view(
            walk, filter_edge=lambda u, v: not g[u][v].get("optimized", False)
        )
        before = nx.multi_source_dijkstra_path_length(
            ordinary,
            destinations,
            cutoff=15,
            weight=lambda u, v, e: e.get("walk", e["minutes"]),
        )
        keep = np.zeros_like(access_time, dtype=bool)
        for b in served:
            keep[b["id"]] = f"bench/{b['id']}" in before
        baseline_coverage = pop[keep[a["terrace_id"]]].sum(dtype=float)
    start = ids["hub/0"]
    baseline = dijkstra(model.cost, indices=start)
    if not np.all(np.isfinite(baseline)):
        raise ValueError("Broken access network")
    # Close all segments of one arterial, keeping its access nodes in the graph.
    checks = []
    for road in sorted(
        (
            r
            for r in model.roads
            if r["served"] and r["kind"] not in ("incline", "connector")
        ),
        key=lambda r: -r["length_m"],
    )[:12]:
        matrix = model.cost.copy()
        for u, v in zip(road["nodes"], road["nodes"][1:]):
            i, j = ids[u], ids[v]
            if g[u][v].get("road") != road["id"]:
                continue
            matrix[i, j] = matrix[j, i] = 0
        matrix.eliminate_zeros()
        t = dijkstra(matrix, indices=start)
        targets = [ids[f"bench/{b['id']}"] for b in served]
        loss = np.isinf(t[targets])
        change = t[targets] - baseline[targets]
        checks.append(
            {
                "road": road["id"],
                "lost_benches": int(loss.sum()),
                "mean_delay_min": float(change[~loss].mean())
                if (~loss).any()
                else None,
            }
        )
    return {
        "walk15_before_spurs": float(baseline_coverage / max(bench_pop, 1e-10)),
        "walk15_bench_population_share": float(coverage / max(bench_pop, 1e-10)),
        "nodes": len(g),
        "edges": g.number_of_edges(),
        "closures": checks,
    }


def neighbors(a, records):
    ids = a["terrace_id"]
    z = a["terraced"]
    adj = {b["id"]: set() for b in records}
    walls = []
    max_delta = 0.0
    for axis in (0, 1):
        y, x = np.nonzero(np.diff(ids, axis=axis) != 0)
        y2 = y + 1 - axis
        x2 = x + axis
        pair = np.column_stack((ids[y, x], ids[y2, x2]))
        for i, j in np.unique(pair, axis=0):
            if i and j:
                adj[i].add(int(j))
                adj[j].add(int(i))
        delta = abs(z[y, x] - z[y2, x2])
        max_delta = max(max_delta, float(delta[pair.min(axis=1) > 0].max(initial=0)))
        wall = delta >= 1.5
        walls.append((y[wall], x[wall], axis, pair[wall]))
    for b in records:
        b["adjacent"] = sorted(adj[b["id"]])
    heights = {b["id"]: b["height_m"] for b in records}
    differences = [abs(heights[i] - heights[j]) for i in adj for j in adj[i] if i < j]
    return walls, {
        "groups": int(a["grading_group"].max()),
        "neighbor_pairs": len(differences),
        "median_plot_difference_m": float(np.median(differences)) if differences else 0,
        "p95_plot_difference_m": float(np.percentile(differences, 95))
        if differences
        else 0,
        "max_border_sample_difference_m": max_delta,
    }


class DistrictPlan:
    @classmethod
    def generate(cls, infrastructure, config=None):
        start = time.perf_counter()
        self = cls()
        self.infrastructure = m = infrastructure
        self.config = c = config or DistrictConfig(seed=m.plan.geography.config.seed)
        self.layers = a = analysis(m)
        self.districts = districts(m, a, c)
        self.anchors, self.search = [], []
        if c.layout == "graph":
            self.cells, self.anchors, self.search = optimize(self.districts, m, a, c)
        else:
            self.cells = [tile for zone in self.districts for tile in fit(zone, c)]
        self.roads = street_lines(m, a, self.districts, self.cells, c)
        connect(self.roads, a, m)
        rejected = profiles(self.roads, a, c, m)
        self.station_budget = (
            c.station_links
            if c.station_links >= 0
            else (24 if c.layout == "graph" else 0)
        )
        deferred = 0
        while True:
            for i, r in enumerate(self.roads):
                r["id"] = i
            reserve_streets(a, self.roads)
            self.plots = subdivide(m, a, c, self.cells, self.districts, self.roads)
            earthworks(a)
            self.terraces = terraces(a, c, self.plots, m.plan.geography.layers["ocean"])
            self.graph, self.links, self.junctions = access(
                m, a, self.roads, self.terraces, self.station_budget
            )
            if all(r["served"] for r in self.roads):
                break
            deferred += sum(not r["served"] for r in self.roads)
            self.roads = [r for r in self.roads if r["served"]]
            if not self.roads:
                raise ValueError("No connected street component")
        self.boundaries, grading = neighbors(a, self.terraces)
        self.polygons = shapes(a["plot_id"])
        hyd = environmental(m, a)
        move = mobility(self)
        self.validate()
        interior = [q for q in self.cells if q["interior"]]
        ground = a["infrastructure"][a["urban"]]
        areas = {}
        for plot in self.plots:
            areas.setdefault(plot["district"], []).append(plot["area_m2"])
        uniform = sum(
            np.count_nonzero(abs(np.array(values) / np.median(values) - 1) <= 0.25)
            for values in areas.values()
        )
        self.stats = {
            "optimized_station_links": sum("access_gain" in l for l in self.links),
            "district_size_share": float(uniform / max(1, len(self.plots))),
            "seed": c.seed,
            "districts": len(self.districts),
            "cells": len(self.cells),
            "plots": len(self.plots),
            "grading": grading,
            "canal_audit": audit(m, self.roads, self.links),
            "cell_fit": cell_quality([t["geometry"] for t in self.cells], a),
            "allocation": quality(
                [self.polygons[p["id"]] for p in self.plots],
                [sh.LineString(r["points"]) for r in self.roads],
                a,
            ),
            "plot_uses": dict(Counter(p["use"] for p in self.plots)),
            "interior_cells": len(interior),
            "quad_cells": sum(t["quad"] for t in self.cells),
            "interior_quad_fraction": sum(q["quad"] for q in interior)
            / max(1, len(interior)),
            "terraces": len(self.terraces),
            "served_terraces": sum(b["served"] for b in self.terraces),
            "stepped_km2": float((a["terrace_id"] > 0).sum() * 36e-6),
            "road_km": sum(r["length_m"] for r in self.roads if r["kind"] != "incline")
            / 1000,
            "rejected_clearance": rejected,
            "deferred_roads": deferred,
            "road_counts": dict(Counter(r["kind"] for r in self.roads)),
            "junctions": dict(Counter(j["kind"] for j in self.junctions)),
            "links": dict(Counter(l["kind"] for l in self.links)),
            "cut_m3": float(a["cut"].sum(dtype=float) * 36),
            "fill_m3": float(a["fill"].sum(dtype=float) * 36),
            "flat_reference_m3": float(
                np.sum(abs(ground - np.median(ground)), dtype=float) * 36
            ),
            "hydrology": hyd,
            "mobility": move,
            "generation_s": time.perf_counter() - start,
        }
        if self.search:
            first = [q["trials"][0] for q in self.search]
            chosen = [min(q["trials"], key=lambda v: v["score"]) for q in self.search]
            self.stats["optimization"] = {
                "evaluations": sum(len(q["trials"]) for q in self.search),
                "anchors": len(self.anchors),
                "changed_districts": sum(u != v for u, v in zip(first, chosen)),
                **{
                    key: [
                        float(
                            np.mean([row[key] for row in rows if row[key] is not None])
                        )
                        if any(row[key] is not None for row in rows)
                        else None
                        for rows in (first, chosen)
                    ]
                    for key in (
                        "score",
                        "walk_min",
                        "closure_min",
                        "station_approach_m",
                        "shape_penalty",
                    )
                },
            }
        return self

    def validate(self):
        a = self.layers
        if not np.array_equal(
            a["infrastructure"][a["fixed"]], a["elevation"][a["fixed"]]
        ):
            raise ValueError("Reserved terrain changed")
        if np.any((a["water"] | a["protected"]) & a["road"]):
            raise ValueError("Blocked arterial")
        if any(
            r["grade"] > self.config.max_grade + 1e-5
            for r in self.roads
            if r["kind"] != "incline"
        ):
            raise ValueError("Grade violation")
        if any(
            b["served"] != (f"bench/{b['id']}" in self.graph) for b in self.terraces
        ):
            raise ValueError("Invalid terrace access")
        if any(not r["served"] for r in self.roads):
            raise ValueError("Inaccessible street")
        if not all(np.isfinite(v).all() for v in a.values()):
            raise ValueError("Invalid numeric layer")
        if not all(b["id"] in self.polygons for b in self.terraces):
            raise ValueError("Missing bench outline")

    def path(self, start, end):
        dist, prev = dijkstra(
            self.cost, indices=self.ids[start], return_predecessors=True
        )
        keys = list(self.ids)
        seq = [self.ids[end]]
        while seq[-1] != self.ids[start]:
            seq.append(int(prev[seq[-1]]))
        return float(dist[self.ids[end]]), [keys[i] for i in seq[::-1]]

    def export(self, path, *, include_npz=True):
        from .export import export

        export(self, path, include_npz=include_npz)

    def window(self, key, x=None, y=None, size_m=None, resolution_m=1.5):
        """Sample terrain without blending adjacent terrace elevations."""
        from PIL import Image, ImageDraw

        n = len(self.layers["urban"])
        if x is None and y is None:
            x, y = self.infrastructure.plan.origin
        if size_m is None:
            size_m = n * 6 / 4
        if (
            x is None
            or y is None
            or min(x, y) < 0
            or max(x, y) + size_m > n * 6
            or size_m <= 0
            or resolution_m <= 0
            or size_m % resolution_m
        ):
            raise ValueError("Invalid detail bounds")
        side = round(size_m / resolution_m)
        u = (np.arange(side) + 0.5) * resolution_m
        ix = np.ix_(((n * 6 - y - u[::-1]) / 6).astype(int), ((x + u) / 6).astype(int))
        v = self.layers[key][ix]
        if key in ("terraced", "elevation"):
            # Evaluate the local plane within each coarse pixel.
            lookup = np.zeros((int(self.layers["terrace_id"].max()) + 1, 2), "f")
            for b in self.terraces:
                lookup[b["id"]] = [b["east_grade"], b["north_grade"]]
            ids = self.layers["terrace_id"][ix]
            delta = lookup[ids, 0] * ((x + u) % 6 - 3) + lookup[ids, 1] * (
                (y + u[::-1, None]) % 6 - 3
            )
            if key == "elevation":
                delta[self.layers["road"][ix]] = 0
            v += delta
        if key in ("road", "street_z"):
            # Draw past tile edges to keep wide stroke clipping independent
            # of the window. Quantize on the same world lattice for all tiles.
            pad = int(np.ceil(30 / resolution_m)) + 2
            image = Image.new("F", (side + 2 * pad, side + 2 * pad))
            draw = ImageDraw.Draw(image)
            for r in self.roads:
                pts = r["points"]
                if np.any(pts.max(axis=0) < [x - 30, y - 30]) or np.any(
                    pts.min(axis=0) > [x + size_m + 30, y + size_m + 30]
                ):
                    continue
                q = (
                    np.floor(
                        (pts - [x, y + size_m]) / [resolution_m, -resolution_m]
                    ).astype(int)
                    + pad
                )
                for j in range(len(q) - 1):
                    draw.line(
                        [tuple(q[j]), tuple(q[j + 1])],
                        fill=1 if key == "road" else float(r["height"][j]),
                        width=max(1, round(r["width"] / resolution_m)),
                    )
            v = np.asarray(image)[pad : pad + side, pad : pad + side].astype(v.dtype)
        return v

    def benchmark(self, count=1000):
        rng = np.random.default_rng([self.config.seed, 434])
        samples = []
        names = list(self.ids)
        for u, v in rng.integers(len(names), size=(count, 2)):
            t = time.perf_counter()
            self.path(names[u], names[v])
            samples.append((time.perf_counter() - t) * 1000)
        return {
            "queries": count,
            "median_ms": float(np.median(samples)),
            "p95_ms": float(np.percentile(samples, 95)),
        }
