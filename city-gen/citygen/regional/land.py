"""Conservative aggregation of environmental boundaries into 24 m reservations."""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from citygen.geography import Geography, GeographyConfig

FIELDS = [
    "slope",
    "elevation",
    "flood",
    "ocean",
    "lake",
    "river",
    "wetland",
    "preserve",
    "harbor",
    "wind_axis",
    "wet_speed",
    "dry_speed",
    "ventilation",
    "cooling",
    "solar",
    "navigable",
    "pass",
    "ridge",
    "valley",
    "canal_suitability",
    "accessibility",
    "catchment",
    "stream_order",
    "vegetation",
    "erosion_risk",
    "moisture",
    "bottlenecks",
]
USES = (
    "residential",
    "business",
    "logistics",
    "research",
    "civic",
    "leisure",
    "agriculture",
    "transport",
)


def load_region(path):
    path = Path(path)
    m = json.loads((path / "metadata.json").read_text())
    if m["version"] != 1 or m["origin_sw_m"] != [0, 0] or "parent_size_m" in m["stats"]:
        raise ValueError("Expected a Stage 1 regional export")
    c = GeographyConfig(**m["config"])
    with np.load(path / "layers.npz") as z:
        a = {k: z[k] for k in FIELDS}
    if any(v.shape != (c.n, c.n) for v in a.values()):
        raise ValueError("Inconsistent regional grid")
    g = Geography(c, a, m["stats"])
    g.freeze()
    return g


def blocks(v, k=2):
    m = len(v) // k
    return v.reshape(m, k, m, k)


def mean(v, k=2):
    return blocks(v, k).mean((1, 3), dtype="f")


def any_cell(v, k=2):
    return blocks(v, k).any((1, 3))


def scale(x):
    return np.clip(x, 0, 1).astype("f")


def smooth(v, s):
    return nd.gaussian_filter(v.astype("f"), s)


def line(p, q):
    steps = int(max(abs(p - q)))
    return tuple(np.rint(np.linspace(p, q, steps + 1)).astype(int).T)


def canals(a, c):
    """Short, low-relief links between separate inland water components."""
    water = a["lake"] | a["river"]
    labels, count = nd.label(water, np.ones((3, 3)))
    result = np.zeros_like(water)
    paths = []
    if count < 2 or c.canal_preference == 0:
        return result, paths
    dist, idx = nd.distance_transform_edt(~water, return_indices=True)
    nearest = labels[tuple(idx)]
    sizes = np.bincount(labels.ravel())
    forbidden = a["protected"] | a["wetland"] | a["ocean"] | (a["slope"] > 12)
    scores = []
    for axis in (0, 1):
        b = np.roll(nearest, 1, axis)
        mask = (
            (b != nearest)
            & (sizes[b] > 30)
            & (sizes[nearest] > 30)
            & (dist >= 3)
            & (dist < 25)
        )
        for y, x in np.argwhere(mask):
            if not x or not y:
                continue
            p = idx[:, y, x]
            q = idx[:, y - (axis == 0), x - (axis == 1)]
            if np.max(abs(p - q)) < 6:
                continue
            ij = line(p, q)
            h = a["elevation"][ij]
            if forbidden[ij].any() or water[ij][1:-1].any() or np.ptp(h) > 9:
                continue
            score = (
                a["canal_suitability"][ij].mean() - 0.03 * np.ptp(h) - 0.004 * len(h)
            )
            if score > 0.44 - 0.5 * c.canal_preference:
                scores.append((score, ij))
    for _, ij in sorted(scores, key=lambda v: -v[0]):
        if result[ij].any():
            continue
        result[ij] = True
        paths.append(np.column_stack(ij))
        if len(paths) >= round(6 * c.canal_preference):
            break
        result = nd.binary_dilation(result, iterations=10)
    result[:] = False
    for path in paths:
        result[tuple(path.T)] = True
    return result, paths


def environment(g, c):
    step = g.config.resolution_m
    if 24 % step or g.config.size_m % 192 or "parent_size_m" in g.stats:
        raise ValueError(
            "Use a regional grid with spacing dividing 24 m and extent divisible by 192 m"
        )
    k = int(24 / step)
    a = {}
    for name in FIELDS:
        v = g.layers[name]
        if v.dtype == bool:
            a[name] = any_cell(v, k)
        elif name in ("stream_order", "catchment"):
            a[name] = blocks(v, k).max((1, 3))
        elif name in ("wind_axis", "vegetation"):
            a[name] = v[k // 2 :: k, k // 2 :: k].copy()
        else:
            a[name] = mean(v, k)
    wetland, _ = nd.label(a["wetland"], np.ones((3, 3)))
    significant = np.bincount(wetland.ravel())[wetland] * 576 >= 50000
    a["protected"] = a["preserve"] | (a["wetland"] & significant)
    a["margin"] = a["wetland"] & ~a["protected"]
    a["canal"], paths = canals(a, c)
    water = a["ocean"] | a["lake"] | a["river"]
    a["water"] = water
    flat = np.exp(-a["slope"] / (8 + 10 * c.terraform_intensity))
    safe = 1 - a["flood"]
    access = scale(a["accessibility"] * 2)
    cool = a["cooling"]
    sun = a["solar"]
    shore = np.exp(-nd.distance_transform_edt(~water).astype("f") / 17)
    port = np.exp(-nd.distance_transform_edt(~a["navigable"]).astype("f") / 65)
    habitat = a["ridge"] | (a["vegetation"] == 6)
    a["forest_reserve"] = habitat & (a["slope"] > 26 - 15 * c.ecology)
    a["greenway"] = (
        nd.binary_dilation(
            a["river"] | a["lake"] | a["canal"], iterations=1 + round(c.ecology * 2)
        )
        & ~water
    )
    a["retention"] = (a["flood"] > 0.86) & ~water
    a["protected"] |= a["forest_reserve"]
    a["eligible"] = ~(
        a["protected"]
        | a["margin"]
        | water
        | a["greenway"]
        | a["retention"]
        | a["canal"]
    ) & (a["slope"] < 14 + 23 * c.terraform_intensity)
    a["constraint"] = np.select(
        [
            water,
            a["protected"],
            ~a["eligible"],
            (a["slope"] > 16) | (a["flood"] > 0.5),
            a["slope"] > 6,
        ],
        [5, 4, 3, 2, 1],
        0,
    ).astype("B")
    a["axis"] = (
        np.round(a["wind_axis"] / c.orientation_step) * c.orientation_step % 180
    ).astype("f")
    a["breeze"] = scale(np.minimum(a["wet_speed"] / 5.6, a["dry_speed"] / 4.2))
    # Weights for flatness, drainage, accessibility, cooling, sun, shore, port.
    factors = [flat, safe, access, cool, sun, shore, port]
    weights = [
        [3, 3, 2, 3, 1, 1, 0],
        [3, 2, 5, 1, 0, 1, 1],
        [4, 3, 2, 0, 0, 0, 5],
        [2, 3, 2, 3, 2, 1, 0],
        [3, 4, 4, 1, 1, 0, 0],
        [1, 1, 1, 3, 2, 5, 0],
        [4, 1, 0, 0, 3, 2, 0],
        [4, 4, 4, 0, 0, 0, 1],
    ]
    for name, w in zip(USES, weights):
        field = sum(i * j for i, j in zip(factors, w)) / sum(w)
        if name == "agriculture":
            field *= a["moisture"] * (1 - 0.55 * access)
        a["fit_" + name] = field * a["eligible"]
    a["capacity"] = scale(
        (0.36 * flat + 0.23 * safe + 0.21 * access + 0.12 * cool + 0.08 * a["breeze"])
        * a["eligible"]
    )
    return a, paths
