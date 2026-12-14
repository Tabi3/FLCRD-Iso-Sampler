"""Accessible paths and service lifts. Crossings gain topology only at shared nodes."""

import itertools

import networkx as nx
import numpy as np
from scipy import ndimage as nd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from citygen.infrastructure.layout import index, resample


def pedestrian_grid(a):
    n = len(a["urban"]) // 2
    blocked = a["water"] | a["protected"] | nd.binary_dilation(a["canal"])
    near = nd.binary_dilation(a["urban"][::2, ::2], iterations=11)
    ok = near & ~blocked.reshape(n, 2, n, 2).any((1, 3))
    ids = np.full((n, n), -1, dtype="i")
    ids[ok] = np.arange(ok.sum())
    z = a["elevation"].reshape(n, 2, n, 2).mean((1, 3))[ok]
    y, x = np.nonzero(ok)
    points = np.column_stack([x * 12 + 6, (n - y) * 12 - 6])
    u = []
    v = []
    cost = []
    for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
        mask = ok.copy()
        if dy:
            mask[-1, :] = False
        if dx:
            mask[:, (-1 if dx > 0 else 0)] = False
        j = np.roll(ids, (-dy, -dx), axis=(0, 1))
        mask &= j >= 0
        if dx and dy:
            mask &= np.roll(ok, -dy, 0) & np.roll(ok, -dx, 1)
        i, j = ids[mask], j[mask]
        u.append(i)
        v.append(j)
        cost.append(12 * np.hypot(dx, dy) + 4 * np.abs(z[i] - z[j]))
    g = sparse.csr_matrix(
        (np.concatenate(cost), (np.concatenate(u), np.concatenate(v))),
        shape=(len(z), len(z)),
    )
    return g + g.T, points, z


def streets(m, roads):
    g = m.graph.copy()
    junctions = {}
    ids = []
    for i, r in enumerate(roads):
        p = r["points"]
        h = r["height"]
        lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        r["nodes"] = []
        # Interior access points keep pedestrian distance to a street realistic.
        breaks = np.unique(
            np.rint(
                np.linspace(0, len(p) - 1, max(3, int(np.ceil(lengths[-1] / 72)) + 1))
            ).astype(int)
        )
        for j, k in enumerate(breaks):
            if k in (0, len(p) - 1):
                key = junctions.setdefault(
                    tuple(p[k].round(3)), f"junction/{len(junctions)}"
                )
            else:
                key = f"street/{i}/{k}"
            r["nodes"].append(key)
            if key not in g:
                g.add_node(key, mode="street", xyz=[*map(float, p[k]), float(h[k])])
                ids.append(key)
            if j:
                last = breaks[j - 1]
                run = float(lengths[k] - lengths[last])
                climb = float(abs(h[k] - h[last]))
                lift = r["kind"] == "incline"
                g.add_edge(
                    r["nodes"][-2],
                    key,
                    kind=r["kind"],
                    road=i,
                    metres=run,
                    minutes=run / (110 if lift else 390)
                    + (0.45 * run / lengths[-1] if lift else 0),
                    walk=run / 78
                    + climb / 60
                    + (0.45 * run / lengths[-1] if lift else 0),
                )
    return g, ids, junctions


def highway(m, roads, g, ids, a):
    # Direct ramps are possible only with suitable run, approach and dry land.
    ramps = []
    coords = np.array([g.nodes[k]["xyz"] for k in ids])
    tree = cKDTree(coords[:, :2])
    n = len(a["urban"])
    hard = a["water"] | a["protected"] | m.layers["supports"] | m.layers["portals"]
    hard |= nd.binary_dilation(a["canal"], structure=np.ones((3, 3)), iterations=2)
    for i, r in enumerate(m.sections):
        if r["mode"] != "highway":
            continue
        ends = (f"highway/{r['start']}", f"highway/{r['end']}")
        if not g.has_edge(*ends):
            continue
        p = r["points"]
        h = r["height"]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        selected = []
        for off in np.arange(360, s[-1] - 180, 1350):
            choices = []
            for j in range(
                np.searchsorted(s, off),
                min(len(s) - 2, np.searchsorted(s, off + 880)),
                10,
            ):
                if abs(h[j] - a["elevation"][index(p[j], n, 6)]) > 14:
                    continue
                u = p[j + 1] - p[j]
                u /= np.linalg.norm(u)
                for k in tree.query_ball_point(p[j], 380):
                    v = coords[k, :2] - p[j]
                    run = np.linalg.norm(v)
                    if run < 95 or abs(coords[k, 2] - h[j]) > 0.055 * run:
                        continue
                    cosine = abs(v @ u / run)
                    if 0.73 < cosine < 0.98:
                        choices.append((run + 3 * abs(coords[k, 2] - h[j]), j, k))
            for _, j, k in sorted(choices):
                if any(abs(s[j] - s[old]) < 850 for old, _ in selected):
                    continue
                v = coords[k, :2] - p[j]
                u = p[j + 1] - p[j]
                ctrl = p[j] + u / np.linalg.norm(u) * np.sign(
                    u @ v
                ) * 0.45 * np.linalg.norm(v)
                t = np.linspace(0, 1, 100)[:, None]
                q = resample(
                    (1 - t) ** 2 * p[j] + 2 * t * (1 - t) * ctrl + t**2 * coords[k, :2],
                    3,
                )
                ij = index(q, n, 6)
                if hard[ij].any():
                    continue
                hq = np.linspace(h[j], coords[k, 2], len(q))
                conflict = False
                for mode in ("rail", "metro", "tram"):
                    if mode in m.layers and np.any(
                        m.layers[mode][ij] & (abs(m.layers[mode + "_z"][ij] - hq) < 6)
                    ):
                        conflict = True
                if conflict:
                    continue
                key = f"ramp/{len(ramps)}"
                g.add_node(
                    key, mode="interchange", xyz=[*map(float, p[j]), float(h[j])]
                )
                selected.append((j, key))
                length = float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
                g.add_edge(
                    key, ids[k], kind="ramp", metres=length, minutes=length / 520
                )
                ramps.append(
                    {
                        "points": q,
                        "height": hq,
                        "kind": "ramp",
                        "start": key,
                        "end": ids[k],
                    }
                )
                break
        if selected:
            old = g.get_edge_data(*ends)
            g.remove_edge(*ends)
            for (i1, k1), (i2, k2) in itertools.pairwise(
                [(0, ends[0]), *sorted(selected), (len(p) - 1, ends[1])]
            ):
                fraction = float((s[i2] - s[i1]) / s[-1])
                g.add_edge(
                    k1,
                    k2,
                    kind="highway",
                    metres=fraction * old["metres"],
                    minutes=fraction * old["minutes"],
                )
    return ramps


def classify(g, junctions, roads, m, a):
    results = []
    transit = (
        cKDTree([m.graph.nodes[k]["xyz"][:2] for k in m.stations])
        if m.stations
        else None
    )
    for (x, y), key in junctions.items():
        angles = []
        for u in g[key]:
            attr = g[key][u]
            if "road" not in attr:
                continue
            r = roads[attr["road"]]
            p = r["points"]
            target = p[1] if key == r["nodes"][0] else p[-2]
            angles.append(np.degrees(np.arctan2(target[1] - y, target[0] - x)) % 360)
        d = len(angles)
        gaps = np.diff(np.r_[sorted(angles), min(angles) + 360])
        kind = {
            1: "terminal",
            2: "bend",
            3: "Y" if gaps.max() < 159 else "T",
            4: "cross" if abs(gaps - 90).max() < 15 else "oblique",
        }.get(d, "multi")
        if (
            d >= 4
            and gaps.min() > 48
            and (transit is None or transit.query([x, y])[0] > 250)
        ):
            adj = [g[key][u] for u in g[key] if "road" in g[key][u]]
            if all(
                roads[e["road"]]["length_m"] > 160 and roads[e["road"]]["grade"] < 0.035
                for e in adj
            ):
                y0, x0 = index(np.array([x, y]), len(a["urban"]), 6)
                sl = np.s_[max(0, y0 - 6) : y0 + 7, max(0, x0 - 6) : x0 + 7]
                if (
                    not (a["water"][sl] | a["protected"][sl] | a["fixed"][sl]).any()
                    and np.ptp(a["terraced"][sl]) < 3
                ) and all(
                    np.hypot(x - r["xyz"][0], y - r["xyz"][1]) > 650
                    for r in results
                    if r["kind"] == "roundabout"
                ):
                    kind = "roundabout"
        results.append(
            {
                "node": key,
                "xyz": g.nodes[key]["xyz"],
                "degree": d,
                "kind": kind,
                "angles": sorted(angles),
            }
        )
    return results


def access(m, a, roads, benches, station_budget=0):
    g, ids, junctions = streets(m, roads)
    junction_types = classify(g, junctions, roads, m, a)
    links = highway(m, roads, g, ids, a)
    grid, points, z = pedestrian_grid(a)
    tree = cKDTree(points)
    n = len(a["urban"])

    def positions(keys):
        return np.array([g.nodes[k]["xyz"][:2] for k in keys])

    def sources(keys):
        distances, idx = tree.query(positions(keys))
        return {int(i): name for i, name, d in zip(idx, keys, distances) if d < 45}

    def nearest(src):
        return dijkstra(
            grid, indices=list(src), min_only=True, return_predecessors=True
        )

    def trace(start, prev):
        seq = [int(start)]
        while prev[seq[-1]] >= 0:
            seq.append(int(prev[seq[-1]]))
        return seq

    def link(u, v, seq, kind, preview=False):
        xyz = np.vstack(
            [
                g.nodes[u]["xyz"],
                np.column_stack((points[seq], z[seq])),
                g.nodes[v]["xyz"],
            ]
        )
        delta = np.diff(xyz, axis=0)
        run = np.linalg.norm(delta[:, :2], axis=1)
        rise = abs(delta[:, 2])
        if np.any(rise > run * 0.083 + 0.3):
            kind = "lift" if rise.max() > 2.5 else "ramp_walk"
        # Only the endpoints of a vertical link share plan coordinates.
        if len(seq) > 1:
            ij = index(xyz[1:-1, :2], n, 6)
            if (a["water"][ij] | a["protected"][ij]).any():
                return False
        for edge in [xyz[:2, :2], xyz[-2:, :2]]:
            test = index(resample(edge, 2), n, 6)
            if a["water"][test].any() or a["protected"][test].any():
                return False
        minutes = float(
            run.sum() / 78 + rise.sum() / 55 + (0.6 if kind == "lift" else 0)
        )
        if preview:
            return minutes
        g.add_edge(
            u, v, kind=kind, metres=float(run.sum()), walk=minutes, minutes=minutes
        )
        links.append(
            {
                "start": u,
                "end": v,
                "kind": kind,
                "points": xyz[:, :2],
                "height": xyz[:, 2],
            }
        )
        return True

    # Each approach is routed on dry land. Stations can sit at a different Z.
    anchors = [name for name in g if name.startswith("hub/")] + m.stations
    road_sources = sources(ids)
    if not road_sources:
        raise ValueError("No accessible arterial junction")
    d, prev, orig = nearest(road_sources)
    for key in anchors:
        xy = g.nodes[key]["xyz"][:2]
        gap, start = tree.query(xy)
        if gap < 55 and d[start] < 1600:
            link(key, road_sources[orig[start]], trace(start, prev), "station_access")
    # Connect disjoint road loops to the closest reachable street or hub.
    for _ in range(3):
        connected = nx.node_connected_component(g, "hub/0")
        source = sources([k for k in ids + anchors if k in connected])
        if not source:
            break
        d, prev, orig = nearest(source)
        changed = False
        for group in nx.connected_components(g):
            if "hub/0" in group:
                continue
            candidates = sources(sorted(group))
            for start in sorted(candidates, key=lambda v: d[v]):
                if d[start] > 2300:
                    break
                if link(
                    candidates[start], source[orig[start]], trace(start, prev), "feeder"
                ):
                    changed = True
                    break
        if not changed:
            break
    connected = nx.node_connected_component(g, "hub/0")
    street = sources([k for k in ids if k in connected])
    if not street:
        raise ValueError("Districts have no hub access")
    d, prev, orig = nearest(street)
    # Place access at a landing on the same shelf rather than at its centroid.
    labels = a["terrace_id"][index(points, n, 6)]
    road_z = np.zeros(len(points))
    for i, key in street.items():
        road_z[i] = g.nodes[key]["xyz"][2]
    penalty = d + 10 * abs(z - road_z[orig]) + 10 * abs(z - z[orig])
    penalty[orig < 0] = np.inf
    candidates = np.flatnonzero((labels > 0) & np.isfinite(penalty))
    best = {}
    for i in candidates[np.argsort(penalty[candidates])[::-1]]:
        best[int(labels[i])] = int(i)
    for b in benches:
        key = f"bench/{b['id']}"
        pt = points[best[b["id"]]] if b["id"] in best else np.array(b["center"])
        b["entrance"] = pt.tolist()
        ij = index(pt, n, 6)
        x, y = pt
        b["served"] = False
        # Start at a dry access pad that still lies on the terrace after road grading.
        gap, start = tree.query(pt)
        if gap > 30 or d[start] > 1000:
            continue
        g.add_node(
            key, mode="bench", xyz=[float(x), float(y), float(a["elevation"][ij])]
        )
        if link(key, street[orig[start]], trace(start, prev), "terrace_access"):
            b["served"] = True
            b["access_node"] = street[orig[start]]
            b["access_type"] = links[-1]["kind"]
        else:
            g.remove_node(key)
    # Explicitly retire unserved footprints from the development allocation.
    a["served"] = np.isin(a["terrace_id"], [b["id"] for b in benches if b["served"]])
    a["deferred"] = (a["terrace_id"] > 0) & ~a["served"]
    g = g.subgraph(nx.node_connected_component(g, "hub/0")).copy()
    links = [l for l in links if l["start"] in g and l["end"] in g]
    for r in roads:
        r["served"] = r["nodes"][0] in g
    if station_budget and all(r["served"] for r in roads) and m.stations:
        # Candidate spurs have to follow the same dry paths and elevation
        # rules as other access routes. Keep one per station sector and band.
        src = sources([s for s in m.stations if s in g])
        options = {}
        if src:
            d, prev, orig = nearest(src)
            for start, key in street.items():
                if not 65 < d[start] < 600:
                    continue
                station = src[orig[start]]
                if g.has_edge(key, station):
                    continue
                dx, dy = points[start] - points[orig[start]]
                sector = round(np.arctan2(dy, dx) * 4 / np.pi)
                group = station, sector % 8, int(d[start] // 200)
                if group not in options or d[start] < options[group][0]:
                    options[group] = (d[start], key, station, start)
        candidates = []
        for _, key, station, start in options.values():
            seq = trace(start, prev)
            minutes = link(key, station, seq, "station_access", preview=True)
            if minutes:
                candidates.append((key, station, seq, minutes))
        if candidates:
            from .growth import station_spurs

            for k, gain in station_spurs(g, m, benches, candidates, station_budget):
                key, station, seq, _ = candidates[k]
                if link(key, station, seq, "station_access"):
                    links[-1]["access_gain"] = gain
                    g[key][station]["optimized"] = True
    return g, links, junction_types
