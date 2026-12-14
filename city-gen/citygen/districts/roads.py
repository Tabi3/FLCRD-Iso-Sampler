"""Assemble shared rims and fit continuous vertical profiles for arterial streets."""

import itertools

import networkx as nx
import numpy as np
import shapely as sh
from scipy import ndimage as nd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from shapely import LineString

from citygen.infrastructure.layout import index, resample

from .mesh import parts


def aligned(points):
    """Resolve a chord into adjacent 15 degree bearings without moving junctions."""
    result = [points[0]]
    step = np.pi / 12
    for start, end in itertools.pairwise(points):
        vec = end - start
        theta = np.arctan2(vec[1], vec[0])
        lo = np.floor(theta / step) * step
        length = np.linalg.norm(vec)
        along = length * np.sin(lo + step - theta) / np.sin(step)
        if min(along, length * np.sin(theta - lo) / np.sin(step)) > 1e-5:
            corner = start + along * np.array([np.cos(lo), np.sin(lo)])
            # Pick the order that makes the gentler approach to the previous arm.
            alternate = start + (end - corner)
            if len(result) > 1:
                last = start - result[-2]
                if (
                    last @ (alternate - start) / np.linalg.norm(alternate - start)
                    > last @ (corner - start) / along
                ):
                    corner = alternate
            result.append(corner)
        result.append(end)
    return np.asarray(result)


def soften(line, tolerance=7):
    pts = aligned(np.asarray(line.simplify(tolerance).coords))
    if len(pts) == 2:
        return resample(pts, 5)
    out = [pts[0]]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        u = a - b
        v = c - b
        l1, l2 = np.linalg.norm(u), np.linalg.norm(v)
        r = min(26, 0.45 * l1, 0.45 * l2)
        t = np.linspace(0, 1, 9)[:, None]
        out.extend(b + ((1 - t) ** 2 * u / l1 + t * t * v / l2) * r)
    out.append(pts[-1])
    return resample(out, 5)


def street_lines(m, a, zones, tiles, c):
    union = sh.union_all([t["geometry"].boundary for t in tiles], grid_size=0.2)
    lines = list(parts(sh.line_merge(union), LineString))
    merger = nx.utils.UnionFind()
    for l in lines:
        if l.length < 35:
            merger.union(l.coords[0], l.coords[-1])
    centers = {
        pt: tuple(np.mean(sorted(group), axis=0).round(2))
        for group in merger.to_sets()
        for pt in group
    }
    n = len(a["urban"])
    station = np.array([m.graph.nodes[k]["xyz"][:2] for k in m.stations])
    transit = cKDTree(station) if len(station) else None
    # Reserve the full width of water and protected margins. Tunnels and
    # viaducts remain permeable only if sufficient vertical clearance survives.
    hard = (
        a["protected"]
        | a["water"]
        | a["barrier"]
        | m.layers["supports"]
        | m.layers["portals"]
    )
    hard |= nd.binary_dilation(a["canal"], structure=np.ones((3, 3)))
    clear = nd.distance_transform_edt(~hard) * 6
    highway = nd.distance_transform_edt(~m.layers.get("highway", a["barrier"])) * 6
    result = []
    for l in lines:
        if l.length < 35:
            continue
        seq = list(l.coords)
        for i in (0, -1):
            seq[i] = centers.get(seq[i], seq[i])
        if seq[0] == seq[-1] and l.length < 110:
            continue
        geom = sh.remove_repeated_points(LineString(seq))
        if geom.length < 35:
            continue
        p = soften(geom)
        ij = index(p, n, 6)
        if clear[ij].min() < 13 or not sh.LineString(p).is_simple:
            p = soften(l, 1)
            ij = index(p, n, 6)
            if clear[ij].min() < 12 or not LineString(p).is_simple:
                continue
        district = int(np.bincount(a["district"][ij]).argmax())
        if district == 0:
            district = int(
                np.bincount(a["district"][ij], minlength=len(zones) + 1)[1:].argmax()
                + 1
            )
        zone = zones[district - 1]
        near = transit.query(p)[0].min() if transit else np.inf
        if highway[ij].mean() < 98:
            kind, width = "service", 16
        elif near < 155 * c.transit_priority:
            kind, width = "transit", 32
        elif zone["kind"] == "core":
            kind, width = "boulevard", 38
        elif zone["kind"] == "hillside":
            kind, width = "hillside", 18
        elif l.length < 125:
            kind, width = "connector", 18
        else:
            kind, width = "arterial", 24
        width = min(width, 2 * int(clear[ij].min() - 6))
        result.append({"points": p, "kind": kind, "width": width, "district": district})
    # Node true intersections introduced while smoothing or merging short arms.
    geometries = [LineString(r["points"]) for r in result]
    if not geometries:
        raise ValueError("No usable district roads")
    tree = sh.STRtree(geometries)
    cuts = [set() for r in result]
    for i, line in enumerate(geometries):
        for j in tree.query(line, predicate="crosses"):
            if j <= i:
                continue
            pts = sh.get_parts(line.intersection(geometries[j]))
            for pt in pts:
                if pt.geom_type != "Point":
                    continue
                for h in (i, j):
                    cuts[h].add(float(geometries[h].project(pt)))
    from shapely.ops import substring

    roads = []
    for l, r, split in zip(geometries, result, cuts):
        if not split and not l.is_ring:
            roads.append(r)
            continue
        if l.is_ring:
            split.update([l.length / 3, 2 * l.length / 3])
        breaks = [0, *sorted(d for d in split if 0.01 < d < l.length - 0.01), l.length]
        for u, v in itertools.pairwise(breaks):
            if v - u < 0.01:
                continue
            roads.append(dict(r, points=resample(substring(l, u, v).coords, 5)))
    return roads


def profiles(roads, a, c, m):
    # Combine all endpoints before solving heights. For an edge of length L,
    # shortest-path envelopes are Lipschitz with constant max_grade.
    nodes = {}
    ii = []
    jj = []
    dd = []
    pos = []
    for r in roads:
        p = r["points"]
        keys = []
        for j, q in enumerate(p):
            if j == 0 or j == len(p) - 1:
                key = tuple(q.round(3))
                if key in nodes:
                    keys.append(nodes[key])
                    continue
                nodes[key] = len(pos)
            keys.append(len(pos))
            pos.append(q)
        r["idx"] = np.array(keys)
        distance = np.linalg.norm(np.diff(p, axis=0), axis=1)
        r["length_m"] = float(distance.sum())
        ii.extend(keys[:-1])
        jj.extend(keys[1:])
        dd.extend(distance)
    p = np.array(pos)
    z = a["infrastructure"][index(p, len(a["urban"]), 6)].astype(float)
    # Treat excessive climbs as inclined transit with accessible, service-capable cabins.
    keep = np.ones(len(dd), bool)
    offset = 0
    for r in roads:
        ids = r["idx"]
        k = len(ids) - 1
        rise = abs(z[ids[0]] - z[ids[-1]])
        if rise > c.max_grade * r["length_m"] + 10:
            r.update(kind="incline", width=10)
            keep[offset : offset + k] = False
        offset += k
    i = np.asarray(ii)[keep]
    j = np.asarray(jj)[keep]
    # Deduplicate coincident edges by minimum cost.
    pairs = np.minimum(i, j) * np.int64(len(z)) + np.maximum(i, j)
    _, unique = np.unique(pairs, return_index=True)
    cost = np.asarray(dd)[keep][unique] * c.max_grade
    i = i[unique]
    j = j[unique]

    def envelope(v):
        offset = v.min() - 1
        graph = sparse.csr_matrix(
            (
                np.r_[cost, cost, v - offset],
                (np.r_[i, j, np.full(len(v), len(v))], np.r_[j, i, np.arange(len(v))]),
            ),
            shape=(len(v) + 1, len(v) + 1),
        )
        return dijkstra(graph, indices=len(v))[:-1] + offset

    elevation = (envelope(z) - envelope(-z)) * 0.5
    constraints = clearance(roads, m)
    shared = np.concatenate([r["idx"] for r in roads])
    # Propagate clearance corrections along the same graph as the grade cap.
    lo = np.full(len(z), -1e4)
    hi = np.full(len(z), 1e4)
    for ids, deck, mode in constraints:
        v = shared[ids]
        if mode == "active":
            continue
        for run in np.split(np.arange(len(ids)), np.flatnonzero(np.diff(ids) > 1) + 1):
            group = v[run]
            h = deck[run]
            if np.median(elevation[group] - h) > 0:
                np.maximum.at(lo, group, h + 7)
            else:
                np.minimum.at(hi, group, h - 7)
    upper = envelope(hi)
    lower = -envelope(-lo)
    elevation = np.maximum(np.minimum(elevation, upper), lower)
    for r in roads:
        idx = r.pop("idx")
        h = elevation[idx]
        distance = np.linalg.norm(np.diff(r["points"], axis=0), axis=1)
        if r["kind"] == "incline":
            h = np.linspace(h[0], h[-1], len(h))
        r["height"] = h
        r["grade"] = float((abs(np.diff(h)) / np.maximum(distance, 0.0001)).max())
        r["ground"] = z[idx]
        r["structure"] = np.where(
            h - z[idx] > 3, 1, np.where(h - z[idx] < -3, 2, 0)
        ).astype("B")
    # Reject unresolved overlaps rather than emitting false intersections.
    height = np.concatenate([r["height"] for r in roads])
    owner = np.repeat(np.arange(len(roads)), [len(r["points"]) for r in roads])
    for r in roads:
        r["crosswalk"] = False
    reject = set()
    for ids, h, mode in constraints:
        for rid in np.unique(owner[ids[abs(height[ids] - h) < 6]]):
            if mode == "active":
                roads[rid]["crosswalk"] = True
            else:
                reject.add(int(rid))
    roads[:] = [r for j, r in enumerate(roads) if j not in reject]
    return len(reject)


def reserve_streets(a, roads):
    n = len(a["urban"])
    surface = a["infrastructure"]
    points = np.concatenate([r["points"] for r in roads])
    heights = np.concatenate([r["height"] for r in roads])
    widths = np.concatenate([np.full(len(r["points"]), r["width"]) for r in roads])
    ids = np.concatenate([np.full(len(r["points"]), i) for i, r in enumerate(roads)])
    codes = np.concatenate([r["structure"] for r in roads])
    mask = np.zeros_like(a["urban"])
    mask[index(points, n, 6)] = True
    y, x = np.nonzero(nd.binary_dilation(mask, iterations=7))
    d, k = cKDTree(points).query(np.column_stack(((x + 0.5) * 6, (n - y - 0.5) * 6)))
    street = ~(a["protected"] | a["water"])[y, x] & (d <= widths[k] / 2)
    ij = y[street], x[street]
    a["street_id"] = np.zeros((n, n), "i")
    a["street_id"][ij] = ids[k[street]] + 1
    a["street_z"] = np.zeros_like(surface)
    a["street_z"][ij] = heights[k[street]]
    a["road"] = a["street_id"] > 0
    a["elevated"] = np.zeros_like(mask)
    a["underground"] = np.zeros_like(mask)
    a["elevated"][ij] = codes[k[street]] == 1
    a["underground"][ij] = codes[k[street]] == 2
    a["_corridor"] = y, x, heights[k], widths[k], codes[k], d


def earthworks(a):
    y, x, height, width, code, d = a.pop("_corridor")
    surface = a["infrastructure"]
    delta = height - surface[y, x]
    gradeable = (
        ~a["fixed"][y, x]
        & (a["plot_id"][y, x] == 0)
        & (code == 0)
        & (abs(delta) < 5)
        & a["urban"][y, x]
    )
    final = surface.copy()
    final[y, x] += np.where(
        gradeable, delta * np.clip((width / 2 + 9 - d) / 9, 0, 1), 0
    ).astype("f")
    a["elevation"] = final


def connect(roads, a, m):
    """Reconcile separated district networks only after intra-district noding."""
    groups = nx.utils.UnionFind()
    lines = []
    arms = {}
    for r in roads:
        p = r["points"]
        u, v = map(tuple, p[[0, -1]].round(3))
        groups.union(u, v)
        lines.append(LineString(p))
        for key, arm in [(u, p[1] - p[0]), (v, p[-2] - p[-1])]:
            arms.setdefault(key, []).append(arm / np.linalg.norm(arm))
    nodes = sorted(arms)
    pts = np.array(nodes)
    tree = sh.STRtree(lines)
    n = len(a["urban"])
    keepout = a["protected"] | a["water"] | m.layers["portals"] | m.layers["supports"]
    keepout |= nd.binary_dilation(a["canal"], structure=np.ones((3, 3)))
    dist = nd.distance_transform_edt(~keepout) * 6
    added = []
    pairs = cKDTree(pts).query_pairs(520, output_type="ndarray")
    lengths = np.linalg.norm(pts[pairs[:, 0]] - pts[pairs[:, 1]], axis=1)
    for h in np.argsort(lengths):
        i, j = pairs[h]
        u, v = nodes[i], nodes[j]
        if groups[u] == groups[v] or lengths[h] < 30:
            continue
        axis = (pts[j] - pts[i]) / lengths[h]
        if max(arms[u] @ axis) > 0.87 or max(arms[v] @ -axis) > 0.87:
            continue
        link = LineString([pts[i], pts[j]])
        if tree.query(link, predicate="crosses").size or any(
            link.crosses(l) for l in added
        ):
            continue
        p = soften(link)
        curved = LineString(p)
        if tree.query(curved, predicate="crosses").size or any(
            curved.crosses(l) for l in added
        ):
            continue
        ij = index(p, n, 6)
        if dist[ij].min() < 16:
            continue
        roads.append({"points": p, "kind": "interdistrict", "width": 18, "district": 0})
        added.append(curved)
        groups.union(u, v)


def clearance(roads, m):
    """Gather nearby decks, keeping independent constraints for stacked modes."""
    pts = np.concatenate([r["points"] for r in roads])
    widths = np.concatenate([np.full(len(r["points"]), r["width"] / 2) for r in roads])
    tree = cKDTree(pts)
    constraints = []
    for section in m.sections:
        p = section["points"]
        radius = section["width"] / 2 + widths.max() + 4
        ids = np.unique(np.concatenate(tree.query_ball_point(p, radius)).astype(int))
        if not ids.size:
            continue
        dist, j = cKDTree(p).query(pts[ids])
        near = dist < widths[ids] + section["width"] / 2 + 3
        if near.any():
            constraints.append((ids[near], section["height"][j[near]], section["mode"]))
    return constraints
