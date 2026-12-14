"""Connected urban expansion, activity generation and grading reservations."""

import numpy as np
from scipy import ndimage as nd

from .land import line, scale, smooth
from .network import raster_routes

RADII = {
    "core": 3100,
    "secondary": 1720,
    "town": 990,
    "local": 550,
    "intermediate": 320,
}


def reserve(a, nodes, k, c):
    n = len(a["eligible"])
    vents = np.zeros((n, n), bool)
    parks = vents.copy()
    for r in nodes[:k]:
        y, x = divmod(r["cell"], n // 2)
        p = np.array([y * 2 + 1, x * 2 + 1])
        if r["kind"] not in ("core", "secondary", "town"):
            continue
        angle = np.radians(a["axis"][tuple(p)])
        axis = np.array([-np.sin(angle), np.cos(angle)])
        reach = RADII[r["kind"]] / 24
        offset = np.array([axis[1], -axis[0]]) * reach * 0.26
        opts = []
        for sign in (1, -1):
            q = p + sign * offset
            ij = line(
                np.clip(q - reach * axis, 0, n - 1), np.clip(q + reach * axis, 0, n - 1)
            )
            opts.append((a["breeze"][ij].mean(), ij))
        quality, ij = max(opts, key=lambda pair: pair[0])
        if quality * c.wind_alignment > 0.18:
            vents[ij] = True
        if r["kind"] == "town" or not c.ecology:
            continue
        y0, x0 = np.ogrid[:n, :n]
        d = np.hypot(y0 - p[0], x0 - p[1])
        ok = (d > 0.35 * reach) & (d < reach * 0.83) & a["eligible"]
        if ok.any():
            y1, x1 = np.unravel_index(
                np.where(ok, a["fit_leisure"] + 0.12 * vents, -1).argmax(), ok.shape
            )
            parks |= (y0 - y1) ** 2 + (x0 - x1) ** 2 < (reach * 0.14 * c.ecology) ** 2
    vents = nd.binary_dilation(vents, iterations=1 + int(c.wind_alignment > 0.8))
    # Leave all already selected sites clear.
    for r in nodes:
        y, x = divmod(r["cell"], n // 2)
        pad = np.s_[max(0, y * 2 - 2) : y * 2 + 4, max(0, x * 2 - 2) : x * 2 + 4]
        vents[pad] = False
        parks[pad] = False
    a["ventilation_corridor"] = vents & ~a["water"]
    a["park"] = parks & a["eligible"]
    a["eligible"] &= ~(vents | parks)
    a["constraint"][vents | parks] = np.maximum(3, a["constraint"][vents | parks])


def expand(a, c, nodes, k, dist, routes):
    m = len(a["eligible"]) // 2
    access = np.exp(
        -nd.distance_transform_edt(raster_routes(routes, 2 * m) == 0) * 24 / 400
    ).astype("f")
    a["transit_access"] = access
    radii = np.array([RADII[r["kind"]] for r in nodes[:k]], "f")
    radii[0] *= 0.8 + c.concentration
    d = dist[:k] / radii[:, None]
    # Allocate the metropolitan system to the closest subcenters by travel cost.
    inner = np.zeros(k, bool)
    inner[0] = True
    owner = d.argmin(axis=0)
    impedance = d.min(axis=0).reshape(m, m)

    def up(v):
        return v.reshape(m, m).repeat(2, 0).repeat(2, 1)

    city = up(owner)
    reachable = up(np.isfinite(impedance))
    available = a["eligible"] & reachable
    importance = np.exp(-np.minimum(up(impedance), 10)).astype("f")
    quality = importance * (
        0.55 + 0.55 * a["capacity"] + c.transit_priority * 0.45 * access
    )
    rank = smooth(quality, 1.4) + quality * 0.3
    seeds = np.zeros_like(available)
    for r in nodes[:k]:
        y, x = divmod(r["cell"], m)
        seeds[2 * y : 2 * y + 2, 2 * x : 2 * x + 2] = True
    # Limit expansion to land reachable without crossing a reservation.
    available = nd.binary_propagation(seeds, mask=available)
    a["served_land"] = available
    nearest = np.argsort([dist[0, r["cell"]] for r in nodes[:k]])
    areas = np.bincount(city[available], minlength=k)
    cumulative = np.cumsum(areas[nearest])
    split = abs(cumulative - c.core_area_share * available.sum()).argmin() + 1
    inner[nearest[:split]] = True
    for r in nodes[:k]:
        r["central"] = bool(inner[r["id"]])
    rank[seeds] = 10
    goal = min(round(c.urban_coverage * a["eligible"].sum()), int(available.sum()))
    core = inner[city]
    count = min(
        int((core & available).sum()),
        max(round(goal * c.core_area_share), goal - int((~core & available).sum())),
    )
    urban = seeds.copy()
    for mask, target in [(core, count), (~core, goal - count)]:
        idx = np.flatnonzero(available & mask)
        if target:
            urban.flat[idx[np.argpartition(-rank.flat[idx], target - 1)[:target]]] = (
                True
            )
    urban = nd.binary_propagation(seeds, mask=urban)
    # Recover capacity lost to disconnected fragments by growing the best rim cells.
    for _ in range(128):
        missing = goal - int(urban.sum())
        if missing <= 0:
            break
        rim = np.flatnonzero(nd.binary_dilation(urban) & available & ~urban)
        if not len(rim):
            break
        priority = rank.flat[rim] + (core.flat[rim] == ((urban & core).sum() < count))
        take = min(missing, len(rim))
        urban.flat[rim[np.argpartition(-priority, take - 1)[:take]]] = True
    labels, _ = nd.label(urban)
    for r in nodes[:k]:
        y, x = divmod(r["cell"], m)
        r["agglomeration"] = int(labels[2 * y, 2 * x])
    a["urban"] = urban
    a["central"] = urban & core
    a["settlement"] = np.where(urban, city + 1, 0).astype("uint16")
    a["agglomeration"] = labels.astype("i")
    a["intensity"] = scale((0.14 + 0.70 * importance + 0.16 * access) * urban)
    a["vertical"] = scale(
        c.verticality * a["intensity"] * (0.4 + 0.8 * access + 0.35 * core)
    )
    return city


def activity(a, c, nodes, k, city):
    urban = a["urban"]
    access = a["transit_access"]
    intensity = a["intensity"]
    floor = intensity * (1 + 3 * a["vertical"])
    n = len(urban)
    freight = np.zeros_like(urban)
    for node in nodes:
        if node["kind"] in ("road_gate", "rail_gate", "port"):
            y, x = divmod(node["cell"], n // 2)
            freight[y * 2, x * 2] = True
    freight = (
        np.exp(-nd.distance_transform_edt(~freight) / 55) if freight.any() else 0.2
    )
    rng = np.random.default_rng([c.seed, 331])
    specialization = rng.uniform(0.32, 1.65, (6, k))[:, city]
    for j, key in enumerate(
        ("residential", "business", "logistics", "research", "civic", "leisure")
    ):
        bias = (1 - c.mixed_use) * specialization[j] + c.mixed_use
        weight = [
            1.1 - 0.4 * intensity,
            0.35 + intensity * access,
            c.industry * (0.2 + 3 * freight) * (1 - 0.8 * intensity),
            0.32 + 0.28 * access,
            0.36 + 0.16 * intensity,
            0.58 + 0.35 * (1 - intensity),
        ][j]
        a[key] = (floor * a["fit_" + key] * bias * weight).astype("f")
    a["freight"] = a["logistics"] * (1 + 0.5 * access)
    a["employment"] = (
        a["business"]
        + 0.42 * a["logistics"]
        + 0.38 * a["research"]
        + 0.3 * a["civic"]
        + 0.22 * a["leisure"]
    )
    a["population"] = a["residential"] * (
        float(c.population or 1) / a["residential"].sum(dtype="d")
    )
    a["employment"] *= float(c.population or 1) * 0.52 / a["employment"].sum(dtype="d")
    a["night"] = a["population"] * 0.94 + a["employment"] * 0.115
    a["day"] = a["population"] * 0.48 + a["employment"]
    a["use"] = np.where(
        urban,
        np.argmax(
            [
                a[key]
                for key in (
                    "residential",
                    "business",
                    "logistics",
                    "research",
                    "civic",
                    "leisure",
                )
            ],
            axis=0,
        )
        + 1,
        0,
    ).astype("B")


def grading(a, c, routes):
    z = a["elevation"]
    urban = a["urban"]
    floor = smooth(z * urban, 4) / np.maximum(smooth(urban, 4), 1e-6)
    terrace = (a["slope"] > 8) & urban
    target = np.where(terrace, 6 * np.round(floor / 6), floor)
    delta = np.clip(target - z, -12, 12) * urban * c.terraform_intensity
    a["grade_target"] = z + delta
    a["cut"] = np.maximum(-delta, 0)
    a["fill"] = np.maximum(delta, 0)
    a["terrace"] = terrace
    a["subsurface"] = scale(
        urban * a["intensity"] * a["transit_access"] * (1 - a["flood"]) * c.verticality
    )
    a["bridge"] = np.zeros_like(urban)
    for route in routes:
        pts = np.column_stack(np.divmod(route["cells"], len(z) // 2)) * 2 + 1
        for j in route["crossings"]:
            a["bridge"][line(pts[j], pts[j + 1])] = True
    a["strategy"] = np.select(
        [
            a["bridge"],
            a["vertical"] > 0.55,
            a["subsurface"] > 0.32,
            terrace,
            abs(delta) > 0.45,
            urban,
        ],
        [6, 4, 5, 3, 2, 1],
        0,
    ).astype("B")
