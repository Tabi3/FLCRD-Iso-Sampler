"""Non-destructive grading, canal cuts and hydraulic reconditioning."""

import numpy as np
from scipy import ndimage as nd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from citygen.geography.hydrology import drain

from .layout import index, resample, xy


def enlarge(v, k):
    return v.repeat(k, 0).repeat(k, 1)


def footprint(points, width, n, step):
    # Only query terrain in pixels within the local centerline buffer.
    ij = index(points, n, step)
    pad = int(np.ceil(width / step)) + 2
    y, x = [
        slice(max(0, int(i.min()) - pad), min(n, int(i.max()) + pad + 1)) for i in ij
    ]
    grid = np.ones((y.stop - y.start, x.stop - x.start), bool)
    grid[ij[0] - y.start, ij[1] - x.start] = False
    i, j = np.nonzero(nd.binary_dilation(~grid, iterations=pad * 2))
    i += y.start
    j += x.start
    q = np.column_stack(((j + 0.5) * step, (n - i - 0.5) * step))
    d, k = cKDTree(points).query(q)
    keep = d <= width
    return (i[keep], j[keep]), d[keep], k[keep]


def prepare(plan, g, c):
    a = plan.layers
    step = g.config.resolution_m
    k = int(24 / step)
    source = g.layers
    base = source["elevation"]
    n = len(base)
    protected = enlarge(a["protected"], k) | source["preserve"] | source["ocean"]
    fixed = (
        protected
        | enlarge(a["margin"], k)
        | source["wetland"]
        | source["river"]
        | source["lake"]
    )
    usable = enlarge(a["urban"], k) & ~fixed
    taper = np.minimum(1, nd.distance_transform_edt(usable).astype("f") * step / 36)
    target = nd.zoom(a["grade_target"], k, order=1, grid_mode=True, mode="nearest")
    z = base + np.clip(target - base, -12, 12) * taper * c.grading
    canal = np.zeros_like(fixed)
    channels = []
    for way in plan.canals:
        vertices = (
            np.column_stack((way[:, 1], len(a["urban"]) - 1 - way[:, 0])) + 0.5
        ) * 24
        # Snap both ends to genuine water pixels within their reserved blocks.
        for end in (0, -1):
            y, x = way[end] * k
            ij = np.argwhere((source["lake"] | source["river"])[y : y + k, x : x + k])
            if not len(ij):
                raise ValueError("Canal reservation misses natural water")
            i, j = ij[np.argmin(np.linalg.norm(ij + 0.5 - k / 2, axis=1))]
            vertices[end] = [(x + j + 0.5) * step, (n - y - i - 0.5) * step]
        p = resample(vertices, step / 3)
        heights = z[index(p, n, step)]
        depth = c.canal_depth
        # A continuous bed below the lower bank, allowing a shallow fall.
        mid = min(float(heights.min()), float(heights[[0, -1]].min()) - depth)
        fall = min(0.003 * len(p) * step / 3, depth * 0.5)
        bed = mid + np.linspace(fall, 0, len(p)) * np.sign(heights[0] - heights[-1])
        ij, d, nearest = footprint(p, c.canal_width / 2 + 18, n, step)
        hard = protected[ij] | source["wetland"][ij]
        inside = d <= c.canal_width / 2
        if np.any(hard & inside):
            channels.append({"points": p, "status": "protected bank", "built": False})
            continue
        target = bed[nearest] + np.maximum(0, d - c.canal_width / 2) * 0.5
        z[ij] = np.where(hard | (fixed[ij] & ~inside), z[ij], np.minimum(z[ij], target))
        canal[ij] |= inside
        channels.append({"points": p, "status": "excavated", "built": True})
    return z, protected, fixed, canal, channels


def pier_routes(plan):
    """Join a ferry access point to the charted lane without disturbing wetland."""
    a = plan.layers
    n = len(a["urban"])
    ok = ~(a["protected"] | a["margin"] | a["river"] | a["lake"] | a["canal"])
    out = []
    for lane in plan.approaches:
        node = plan.nodes[lane["gateway"]]
        start = np.array([node["x"], node["y"]])
        end = np.array(xy(lane["cells"][-1], n // 2))
        ij = np.array(index(np.stack([start, end]), n, 24)).T
        lo = np.maximum(0, ij.min(0) - 60)
        hi = np.minimum(n, ij.max(0) + 61)
        valid = ok[lo[0] : hi[0], lo[1] : hi[1]]
        ids = np.arange(valid.size).reshape(valid.shape)
        u = []
        v = []
        d = []
        for dy, dx in [(1, 0), (0, 1), (1, 1), (1, -1)]:
            mask = valid.copy()
            if dy:
                mask[-1] = False
            if dx:
                mask[:, (-1 if dx > 0 else 0)] = False
            if dx and dy:
                mask &= np.roll(valid, -1, axis=0) & np.roll(valid, -dx, axis=1)
            nxt = np.roll(ids, (-dy, -dx), axis=(0, 1))
            mask &= valid.flat[nxt]
            u.extend(ids[mask])
            v.extend(nxt[mask])
            d.extend(np.full(mask.sum(), np.hypot(dx, dy)))
        G = sparse.csr_matrix((d, (u, v)), shape=(valid.size, valid.size))
        i, j = ids[tuple((ij - lo).T)]
        cost, prev = dijkstra(G, directed=False, indices=i, return_predecessors=True)
        if not np.isfinite(cost[j]) or cost[j] * 24 > max(
            lane["shore_gap_m"] * 3, 1200
        ):
            continue
        path = [j]
        while path[-1] != i:
            path.append(prev[path[-1]])
        y, x = np.array(np.unravel_index(path[::-1], ids.shape)) + lo[:, None]
        p = resample(
            np.vstack(
                (start, np.column_stack(((x + 0.5) * 24, (n - y - 0.5) * 24)), end)
            ),
            3,
        )
        if ok[index(p, n, 24)].all():
            out.append({"gateway": node["id"], "points": p})
    return out


def finish(plan, g, z, fixed, canal, sections, c):
    n = len(z)
    step = g.config.resolution_m
    base = g.layers["elevation"]
    a = {"elevation": z, "canal": canal}
    for key in ("surface", "viaduct", "tunnel", "bridge", "supports", "portals"):
        a[key] = np.zeros_like(fixed)
    best = np.full_like(z, np.inf)
    target = z.copy()
    margin = enlarge(plan.layers["margin"], int(24 / step))
    fixed = fixed | margin
    for r in sections:
        p = r["points"]
        h = r["height"]
        diff = h - r["ground"]
        ij = index(p, n, step)
        wet = fixed[ij] | canal[ij] | margin[ij] | r.get("canal_span", False)
        code = np.where(diff < -5, 2, np.where(diff > 5, 1, 0))
        code[wet & (diff >= 0)] = 3
        code[wet & (diff < 0)] = 2
        r["structure"] = code
        w = r["width"] / 2
        cells, dist, near = footprint(p, w + 15, n, step)
        mask = dist <= max(w, step * 0.72)
        inside = tuple(v[mask] for v in cells)
        if r["mode"] not in a:
            a[r["mode"]] = np.zeros_like(fixed)
            a[r["mode"] + "_z"] = np.zeros_like(z)
        a[r["mode"] + "_z"][inside] = h[near[mask]]
        a[r["mode"]][inside] = True
        for j, key in enumerate(("surface", "viaduct", "tunnel", "bridge")):
            a[key][inside] |= code[near[mask]] == j
        # Blend the roadbed into adjoining slopes. Never fill natural waterways.
        delta = h[near] - z[cells]
        eligible = (
            (code[near] == 0) & ~fixed[cells] & ~canal[cells] & (dist < best[cells])
        )
        weight = np.clip((w + 15 - dist) / 15, 0, 1)
        target[cells] = np.where(
            eligible, z[cells] + weight * np.clip(delta, -7, 7), target[cells]
        )
        best[cells] = np.where(eligible, dist, best[cells])
        portals = np.flatnonzero(np.diff(code == 2)) + 1
        a["portals"][index(p[portals], n, step)] = True
        r["portals"] = portals.tolist()
    z[:] = target
    # A pier is a foundation candidate only where there is solid ground clear of other decks.
    occupied = sum(
        a[key].astype("B")
        for key in ("rail", "metro", "highway", "tram", "active")
        if key in a
    )
    for r in sections:
        s = r["length"]
        p = r["points"]
        support = []
        ij = index(p, n, step)
        valid = (r["structure"] == 1) & ~fixed[ij] & ~canal[ij] & (occupied[ij] == 1)
        for i in np.searchsorted(
            s, np.arange(c.pier_spacing / 2, s[-1], c.pier_spacing)
        ):
            if valid[i]:
                support.append(int(i))
        a["supports"][index(p[support], n, step)] = True
        r["supports"] = support
    a["cut"] = np.maximum(0, base - z)
    a["fill"] = np.maximum(0, z - base)
    if not np.array_equal(base[fixed & ~canal], z[fixed & ~canal]):
        raise ValueError("Protected surface changed")
    hyd = drain(z, g.layers["ocean"], g.layers["rainfall"], step, g.config.stream_area)
    a.update(hyd)
    a["new_water"] = (hyd["river"] | hyd["lake"]) & ~(
        g.layers["river"] | g.layers["lake"] | canal
    )
    a["culvert_review"] = a["surface"] & (hyd["river"] | hyd["lake"])
    return a


def drainage_crossings(a, step):
    """Preliminary gravity conduit inverts along recalculated D8 flow paths."""
    surface = a["surface"].ravel()
    receiver = a["receiver"].ravel()
    count = a["catchment"].ravel()
    n = len(a["elevation"])
    # Largest tributary to each receiving stream cell, including small confluences.
    stream = np.flatnonzero(a["width"])
    upstream = {int(receiver[j]): int(j) for j in stream[np.argsort(count[stream])]}
    labels, num = nd.label(a["culvert_review"], np.ones((3, 3), bool))
    labels = labels.ravel()
    result = []
    a["culvert"] = np.zeros((n, n), bool)
    for label in range(1, num + 1):
        candidates = stream[labels[stream] == label]
        if not len(candidates):
            continue
        mid = int(candidates[count[candidates].argmax()])
        head = mid
        while surface[head] and head in upstream:
            head = upstream[head]
        chain = [head]
        while receiver[chain[-1]] >= 0 and (
            chain[-1] != mid and count[chain[-1]] < count[mid] or surface[chain[-1]]
        ):
            chain.append(int(receiver[chain[-1]]))
        if surface[head] or surface[chain[-1]] or len(chain) < 3:
            continue
        y, x = np.divmod(chain, n)
        xy = np.column_stack([(x + 0.5) * step, (n - y - 0.5) * step])
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        # A long coincident channel needs diversion or viaduct design.
        if distance[-1] > 160:
            continue
        # Preliminary box section, carrying a bed below the graded surface.
        span = max(2.0, float(a["width"].flat[mid]))
        height = min(4.0, max(1.5, 0.45 * span))
        roof_limit = a["elevation"].ravel()[chain] - 1.2 - height
        roof_limit[[0, -1]] += 1.2
        invert = np.minimum.accumulate(roof_limit + distance * 0.005) - distance * 0.005
        a["culvert"].flat[chain] = True
        result.append(
            {
                "site": label,
                "points": np.column_stack([xy, invert]),
                "width_m": span,
                "height_m": height,
                "outlet_drop_m": float(a["elevation"].flat[chain[-1]] - invert[-1]),
                "catchment_km2": float(count[mid] * step**2 / 1e6),
            }
        )
    return result
