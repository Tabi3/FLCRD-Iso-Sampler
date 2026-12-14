"""Terrain-aware movement lattice, explicit bank-to-bank links and gateways."""

import itertools

import numpy as np
from scipy import ndimage as nd
from scipy import sparse
from scipy.sparse import csgraph

from .land import any_cell, line, mean, smooth


def lattice(a):
    hard = any_cell(a["protected"] | a["lake"] | a["ocean"] | (a["slope"] > 38))
    channel = any_cell(a["river"] | a["canal"] | a["margin"]) & ~hard
    dry = ~(hard | channel)
    z = mean(a["elevation"])
    friction = (
        1
        + mean(a["slope"]) * 0.016
        + 0.45 * mean(a["flood"])
        + 0.6 * mean(a["greenway"])
    )
    n = len(dry)
    ids = np.arange(n * n, dtype="i").reshape(n, n)
    rows = []
    cols = []
    data = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        use = dry.copy()
        if dy and dx:
            use &= np.roll(dry, -dy, 0) & np.roll(dry, -dx, 1)
        for length in range(1, 2 if dx and dy else 8):
            j = np.roll(ids, (-dy * length, -dx * length), (0, 1))
            if dy:
                use[-length:] = False
            if dx == 1:
                use[:, -length:] = False
            if dx == -1:
                use[:, :length] = False
            ok = use & dry.ravel()[j]
            p, q = ids[ok], j[ok]
            d = 48 * np.hypot(dx, dy) * length
            cost = d * (friction.flat[p] + friction.flat[q]) / 2 + 4 * abs(
                z.flat[p] - z.flat[q]
            )
            if length > 1:
                cost += 120 + d * 0.55
            rows.append(p)
            cols.append(q)
            data.append(cost)
            use &= channel.ravel()[j]
    G = sparse.csr_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n * n, n * n),
    )
    G += G.T
    _, labels = csgraph.connected_components(G, directed=False)
    allowed = ~any_cell(~a["eligible"])
    members = labels[allowed.ravel()]
    if not members.size:
        raise ValueError("No eligible sites")
    main = labels.reshape(n, n) == np.bincount(members).argmax()
    return G, main, allowed & main


def choose(a, c, G, main, sites):
    n = len(main)
    y, x = np.indices(main.shape)
    rng = np.random.default_rng([c.seed, 200])
    score = mean(smooth(a["capacity"], 13))
    score += c.randomness * 0.13 * nd.zoom(rng.random((12, 12)), n / 12)
    score = (1 - c.symmetry) * score + c.symmetry * (score + score[:, ::-1]) / 2
    reach = np.full(main.shape, np.inf)
    nodes = []
    dist = []
    pred = []

    def add(i, kind):
        i = int(i)
        d, p = csgraph.dijkstra(G, indices=i, return_predecessors=True)
        dist.append(d)
        pred.append(p)
        np.minimum(reach, d.reshape(main.shape), out=reach)
        nodes.append(
            {
                "id": len(nodes),
                "cell": i,
                "kind": kind,
                "x": int(i % n * 48 + 24),
                "y": int((n - i // n) * 48 - 24),
            }
        )

    if sites.sum() < 12:
        raise ValueError("Insufficient connected sites")
    interior = np.minimum.reduce([x, y, n - 1 - x, n - 1 - y])
    rank = score * np.clip(interior / 20, 0.3, 1)
    add(np.where(sites, rank, -np.inf).argmax(), "core")
    area = sites.sum() * 0.002304
    for kind, count, spacing in [
        ("secondary", round(np.sqrt(area) * c.concentration), 3200),
        ("town", round(area / 8), 2100),
        ("local", round(area / 6), 1450),
    ]:
        for _ in range(min(15, count)):
            opportunities = (
                sites
                & (reach > spacing * c.merge_distance)
                & (reach < c.max_travel_m)
                & (rank > 0.29)
            )
            if not opportunities.any():
                break
            add(
                np.where(
                    opportunities, rank * np.clip(reach / spacing, 0.8, 1.25), -1
                ).argmax(),
                kind,
            )
    # Midway service nuclei on long approaches to existing centers.
    for k in range(1, len(nodes)):
        closest = np.argmin([d[nodes[k]["cell"]] for d in dist[:k]])
        d = dist[closest]
        total = d[nodes[k]["cell"]]
        if total < 3000:
            continue
        ok = (
            sites
            & (reach > 950)
            & ((d + dist[k]).reshape(main.shape) < total * 1.08)
            & (rank > 0.32)
        )
        if ok.any():
            add(np.where(ok, rank, -1).argmax(), "intermediate")
    centers = len(nodes)
    # Exits at traversable edges, favoring passes and gentle approaches.
    for edge in (x, y, n - 1 - x, n - 1 - y):
        ok = sites & (edge == 0) & (reach > 720)
        if ok.any():
            quality = (
                score + 0.18 * mean(a["pass"]) + 0.12 * np.clip(reach / 4000, 0, 1)
            )
            add(
                np.where(ok, quality, -1).argmax(),
                "rail_gate" if len(nodes) == centers else "road_gate",
            )
    for kind, key, limit in [
        ("port", "harbor", 1400),
        ("ferry", "navigable", 950),
        ("pass", "pass", 220),
    ]:
        if not a[key].any():
            continue
        d = nd.distance_transform_edt(~any_cell(a[key])) * 48
        ok = sites & (d < limit) & (reach > 600)
        if ok.any():
            quality = score - 0.7 * d / limit
            add(np.where(ok, quality, -10).argmax(), kind)
    if centers < 2:
        raise ValueError("Too little connected land for a regional network")
    return nodes, centers, np.array(dist), np.array(pred)


def path(pred, start, end):
    route = [end]
    while route[-1] != start:
        nxt = int(pred[route[-1]])
        if nxt < 0:
            raise ValueError("Unreachable gateway")
        route.append(nxt)
    return route[::-1]


def make_route(nodes, pred, i, j, n):
    cells = path(pred[i], nodes[i]["cell"], nodes[j]["cell"])
    points = np.column_stack(np.divmod(cells, n))
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    crossings = np.flatnonzero(lengths > 1.5).tolist()
    kinds = {nodes[i]["kind"], nodes[j]["kind"]}
    if "rail_gate" in kinds:
        mode = "intercity"
    elif "road_gate" in kinds:
        mode = "highway"
    elif "port" in kinds:
        mode = "freight"
    elif kinds <= {"secondary", "core", "town"}:
        mode = "metro"
    elif lengths.sum() < 23:
        mode = "active"
    else:
        mode = "tram"
    return {
        "start": i,
        "end": j,
        "mode": mode,
        "cells": cells,
        "length_m": float(lengths.sum() * 48),
        "crossings": crossings,
    }


def raster_routes(routes, n, key=None):
    out = np.zeros((n, n), "f")
    for r in routes:
        points = np.column_stack(np.divmod(r["cells"], n // 2)) * 2 + 1
        mask = np.zeros_like(out, dtype=bool)
        for p, q in itertools.pairwise(points):
            mask[line(p, q)] = True
        out[mask] += r[key] if key else 1.0
    return out


def marine_approaches(a, nodes):
    """Locate candidate offshore approach lanes without dredging or crossing land."""
    deep = ~any_cell(~a["navigable"] | a["preserve"])
    n = len(deep)
    y, x = np.indices(deep.shape)
    edge = deep & ((y == 0) | (x == 0) | (x == n - 1) | (y == n - 1))
    a["marine_lane"] = np.zeros_like(a["eligible"])
    if not edge.any():
        return []
    ids = np.arange(n * n).reshape(n, n)
    rows = []
    cols = []
    for axis in (0, 1):
        i, j = np.take(ids, range(n - 1), axis), np.take(ids, range(1, n), axis)
        ok = deep.flat[i] & deep.flat[j]
        rows.extend(i[ok])
        cols.extend(j[ok])
    G = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n * n, n * n))
    lengths, pred, sources = csgraph.dijkstra(
        G, directed=False, indices=ids[edge], min_only=True, return_predecessors=True
    )
    approaches = []
    for node in nodes:
        if node["kind"] not in ("port", "ferry"):
            continue
        i, j = divmod(node["cell"], n)
        dist = np.hypot(y - i, x - j) * 48
        rank = np.where(np.isfinite(lengths.reshape(n, n)), dist, np.inf)
        endpoint = int(rank.argmin())
        if rank.flat[endpoint] > 1800 or lengths[endpoint] < 2:
            continue
        cells = path(pred, int(sources[endpoint]), endpoint)
        pts = np.column_stack(np.divmod(cells, n)) * 2 + 1
        for p, q in itertools.pairwise(pts):
            a["marine_lane"][line(p, q)] = True
        approaches.append(
            {
                "gateway": node["id"],
                "cells": cells,
                "shore_gap_m": float(rank.flat[endpoint]),
            }
        )
    return approaches
