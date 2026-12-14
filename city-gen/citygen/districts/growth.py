"""Anchor-led street growth and demand-weighted graph search within dry divisions."""

import numpy as np
import shapely as sh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from ..infrastructure.layout import index
from .mesh import merge_fragments
from .quality import plot_shapes


def destinations(zone, m, stations):
    """Fix the same trip endpoints for every candidate, including station approaches."""
    face = zone["geometry"]
    x0, y0, x1, y1 = face.bounds
    x, y = np.meshgrid(np.arange(x0 + 12, x1, 24), np.arange(y0 + 12, y1, 24))
    inside = sh.contains_xy(face, x, y)
    points = np.column_stack((x[inside], y[inside]))
    if not len(points):
        points = np.array(face.representative_point().coords)
    p = m.plan.layers
    ij = index(points, len(p["urban"]), 24)
    demand = []
    if stations is not None:
        distance, _ = stations.query(points)
        i = distance.argmin()
        if distance[i] < 1000:
            demand.append(("station", points[i]))
    for name, key in (
        ("jobs", "employment"),
        ("housing", "population"),
        ("civic", "civic"),
        ("activity", "intensity"),
    ):
        weight = p[key][ij].astype(float)
        if weight.max() <= 0:
            continue
        if demand:
            gap = cKDTree([v for _, v in demand]).query(points)[0]
            weight *= np.clip(gap / zone["pitch"], 0, 1)
        if weight.max() > 0:
            demand.append((name, points[weight.argmax()]))
    if not demand:
        demand.append(("activity", points[0]))
    # Sample the whole site so peripheral residents count in the objective.
    count = min(len(points), 32)
    samples = points[np.linspace(0, len(points) - 1, count, dtype=int)]
    people = p["population"][index(samples, len(p["urban"]), 24)]
    return demand, samples, 1 + people / max(float(np.mean(people)), 1e-9)


def direction(angle):
    t = np.radians(angle)
    return np.array([np.cos(t), np.sin(t)])


def grow(zone, a, anchors, trial, rng, c):
    """Trace axial streets through anchors, then insert perpendicular branches."""
    face = zone["geometry"]
    pitch = zone["pitch"] * (1 if trial == 0 else rng.uniform(0.84, 1.16))
    center = anchors[trial % len(anchors)][1].copy()
    if trial:
        center += rng.uniform(-0.22, 0.22, 2) * pitch
    axis = zone["angle"]
    n = len(a["urban"])
    if trial % 3:
        axis = int(a["field_axis"][index(center, n, 6)])
    # Include a direct desire line between the two primary destinations.
    # Snap the longest run to the same grammar as all other arterials.
    if trial % 4 == 3 and len(anchors) > 1:
        center = anchors[0][1]
        delta = anchors[1][1] - center
        if np.linalg.norm(delta) > pitch * 0.5:
            axis = round(np.degrees(np.arctan2(delta[1], delta[0])) / 15) * 15
    u, v = direction(axis), direction(axis + 90)
    extent = np.array(face.exterior.coords) - center
    reach = np.linalg.norm(extent, axis=1).max() + pitch
    lines = [face.boundary]
    for forward, normal in [(u, v), (v, u)]:
        offsets = extent @ normal
        for k in range(
            int(np.ceil(offsets.min() / pitch)),
            int(np.floor(offsets.max() / pitch)) + 1,
        ):
            origin = center + k * pitch * normal
            tangent = forward
            if k and trial:
                along = np.array([pt for _, pt in anchors])
                nearest = np.argmin(abs((along - origin) @ normal))
                delta = (along[nearest] - origin) @ normal
                if abs(delta) < pitch * 0.22:
                    origin += normal * delta * 0.7
                # Allow a 15 degree change where the local cross field turns.
                field = int(a["field_axis"][index(origin, n, 6)])
                turn = (field - axis + 45) % 90 - 45
                if abs(turn) >= 15 and rng.random() < 1 - 0.72 * c.modularity:
                    tangent = direction(
                        np.degrees(np.arctan2(forward[1], forward[0]))
                        + np.sign(turn) * 15
                    )
            ends = origin + np.array([-2 * reach, 2 * reach])[:, None] * tangent
            # Terminate selected branches at the primary spine for T junctions.
            if k and trial and rng.random() < c.pole_density:
                ends[rng.integers(2)] = origin
            lines.append(sh.LineString(ends))
    # Node the entire arrangement first. Clipping individual chords before
    # noding can leave microscopic gaps at the perimeter.
    planar = sh.union_all(lines)
    faces = sh.get_parts(sh.polygonize(sh.get_parts(planar)))
    faces = faces[
        sh.contains(face, sh.point_on_surface(faces)) & (sh.area(faces) > 1e-5)
    ]
    records = [
        {
            "geometry": q,
            "district": zone["id"],
            "kind": "graph",
            "interior": not q.intersects(face.boundary),
            "quad": len(q.exterior.coords) == 5,
        }
        for q in faces
    ]
    if not records or abs(sh.area(faces).sum() - face.area) > 1:
        return None
    return merge_fragments(records, pitch)


def evaluate(tiles, anchors, samples, weights, a, c, pitch):
    """Score noded routes and close the most used junction-to-junction edge."""
    shapes = [q["geometry"] for q in tiles]
    area, aspect, fill, square = plot_shapes(shapes)
    irregular = np.average(
        (1 - fill)
        + (1 - aspect)
        + 0.4 * (~square)
        + 0.32 * abs(np.log(area / pitch**2)),
        weights=area,
    )
    mesh = sh.line_merge(sh.union_all(sh.boundary(shapes)))
    edges = sh.get_parts(mesh)
    # Retain edge identity during subdivision so a closure removes a whole street.
    xy, owner = sh.get_coordinates(sh.segmentize(edges, 48), return_index=True)
    nodes, inv = np.unique(xy.round(4), axis=0, return_inverse=True)
    good = (np.diff(owner) == 0) & (np.diff(inv) != 0)
    i, j = inv[:-1][good], inv[1:][good]
    street = owner[:-1][good]
    lengths = np.linalg.norm(nodes[i] - nodes[j], axis=1)
    z = a["infrastructure"][index(nodes, len(a["urban"]), 6)]
    minutes = lengths / 78 + abs(z[i] - z[j]) / 60

    # Distinct midpoints keep parallel edges separate.
    def matrix(mask):
        return csr_matrix((minutes[mask], (i[mask], j[mask])), shape=(len(nodes),) * 2)

    tree = cKDTree(nodes)
    gap, starts = tree.query([v for _, v in anchors])
    walk, ends = tree.query(samples)
    priority = np.array(
        [
            1 + 4 * c.transit_priority
            if name == "station"
            else 2
            if name == "jobs"
            else 1
            for name, _ in anchors
        ]
    )
    trips = priority[:, None] * weights
    trips = trips / trips.sum()
    approach = (gap[:, None] + walk) / 78
    graph = matrix(slice(None))
    distances, pred = dijkstra(
        graph, directed=False, indices=starts, return_predecessors=True
    )

    def cost(dist):
        return float(np.sum(trips * (approach + np.minimum(dist[:, ends], 35))))

    normal = cost(distances)
    # Aggregate weighted demand over shortest path trees, including duplicate origins.
    usage = np.zeros(len(edges))
    for row in range(len(starts)):
        load = np.bincount(ends, weights=trips[row], minlength=len(nodes))
        for node in np.argsort(distances[row])[::-1]:
            prev = pred[row, node]
            if prev >= 0:
                load[prev] += load[node]
        usage += np.bincount(
            street,
            weights=np.where(pred[row, j] == i, load[j], 0)
            + np.where(pred[row, i] == j, load[i], 0),
            minlength=len(edges),
        )
    outage = cost(
        dijkstra(matrix(street != usage.argmax()), directed=False, indices=starts)
    )
    # Normalize the length term by expected grid density, not district size.
    density = lengths.sum() * pitch / (2 * area.sum())
    objective = (
        normal
        + c.resilience_weight * max(0, outage - normal)
        + pitch / 78 * (0.55 * irregular + 0.17 * density)
    )
    return {
        "score": float(objective),
        "walk_min": normal,
        "closure_min": outage,
        "station_approach_m": float(gap[0]) if anchors[0][0] == "station" else None,
        "street_m": float(lengths.sum()),
        "shape_penalty": float(irregular),
    }


def optimize(zones, m, a, c):
    station_points = [m.graph.nodes[k]["xyz"][:2] for k in m.stations]
    stations = cKDTree(station_points) if station_points else None
    cells = []
    anchors = []
    history = []
    for zone in zones:
        rng = np.random.default_rng([c.seed, zone["id"], 850])
        targets, samples, weights = destinations(zone, m, stations)
        anchors.extend(
            {"district": zone["id"], "kind": name, "xy": pt.tolist()}
            for name, pt in targets
        )
        trials = []
        best = np.inf
        for trial in range(c.graph_trials):
            proposal = grow(zone, a, targets, trial, rng, c)
            if proposal is None:
                continue
            metrics = evaluate(proposal, targets, samples, weights, a, c, zone["pitch"])
            trials.append({"trial": trial, **metrics})
            if metrics["score"] < best:
                best = metrics["score"]
                chosen = proposal
                winner = trial
        if not trials:
            raise ValueError(f"No complete street graph for district {zone['id']}")
        cells.extend(chosen)
        history.append({"district": zone["id"], "winner": winner, "trials": trials})
    return cells, anchors, history


def station_spurs(g, m, benches, candidates, budget):
    """Greedy facility location using exact marginal gains on the final walk graph."""
    keys = {k: i for i, k in enumerate(g)}
    edges = [
        (keys[u], keys[v], e.get("walk", e["minutes"]))
        for u, v, e in g.edges(data=True)
        if "walk" in e or e.get("section") == -1
    ]
    nodes = [keys[f"bench/{b['id']}"] for b in benches if b["served"]]
    if not nodes or not edges:
        return []
    u, v, t = zip(*edges)
    walk = csr_matrix((t, (u, v)), shape=(len(keys),) * 2)
    walk = walk + walk.T
    stations = [keys[k] for k in m.stations if k in keys]
    base = dijkstra(walk, indices=stations, min_only=True)[nodes]
    starts = [keys[k] for k, _, _, _ in candidates]
    times = (
        dijkstra(walk, indices=starts)[:, nodes]
        + np.array([v[3] for v in candidates])[:, None]
    )
    pop = m.plan.layers["population"]
    centers = np.array([b["center"] for b in benches if b["served"]])
    residents = pop[index(centers, len(pop), 24)]
    weights = (0.15 + residents / max(1e-9, residents.mean())) * np.array(
        [b["area_m2"] for b in benches if b["served"]]
    )
    weights = weights / weights.sum()

    # Cap unconnected journeys, with a bonus for a 15-minute walk to transit.
    def burden(t):
        return np.minimum(t, 45) + 5 * (t > 15)

    best = burden(base)
    alternatives = burden(times)
    length_cost = 1 + np.array([v[3] for v in candidates]) / 10
    chosen = []
    for _ in range(budget):
        gains = np.maximum(0, best - alternatives) @ weights
        i = int(np.argmax(gains / length_cost))
        if gains[i] < 0.001:
            break
        chosen.append((i, float(gains[i])))
        best = np.minimum(best, alternatives[i])
    return chosen
