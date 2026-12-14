"""Physical corridor topology. Coordinates are local east/north metres."""

import itertools
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy import ndimage as nd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from shapely import LineString


@dataclass(frozen=True)
class Design:
    mode: str
    width: float
    grade: float
    radius: float
    speed: float


DESIGNS = [
    Design("rail", 12, 0.032, 260, 100),
    Design("metro", 11, 0.045, 140, 65),
    Design("highway", 24, 0.055, 180, 80),
    Design("tram", 8, 0.065, 32, 35),
    Design("active", 5, 0.083, 10, 15),
]


def xy(cell, n):
    return (cell % n * 48 + 24, (n - cell // n) * 48 - 24)


def index(points, n, step):
    p = np.floor(np.asarray(points) / step).astype(int)
    return (np.clip(n - 1 - p[..., 1], 0, n - 1), np.clip(p[..., 0], 0, n - 1))


def chains(net, stops):
    """Split shared trunks at stations and every change of service membership."""
    junctions = set(stops)
    for i in net:
        if (
            net.degree(i) != 2
            or len(
                {tuple(attrs["services"]) for _, _, attrs in net.edges(i, data=True)}
            )
            != 1
        ):
            junctions.add(i)
    visited = set()
    for i in sorted(junctions):
        for j in sorted(net[i]):
            if (i, j) in visited:
                continue
            seq = [i, j]
            while seq[-1] not in junctions:
                seq.append(next(k for k in net[seq[-1]] if k != seq[-2]))
            for u, v in itertools.pairwise(seq):
                visited.update([(u, v), (v, u)])
            yield seq, net[i][j]["services"]


def arterial(graph, core, n):
    """Edge states price each 45/90 degree bend. No sharp reversals."""
    g = graph.tocoo()
    heading = (
        np.rint(
            np.arctan2(g.col // n - g.row // n, g.col % n - g.row % n) * 4 / np.pi
        ).astype(int)
        % 8
    )
    u = []
    v = []
    w = []
    for turn, penalty in [(0, 0), (1, 510), (-1, 510), (2, 1250), (-2, 1250)]:
        u.append(g.row * 8 + (heading + turn) % 8)
        v.append(g.col * 8 + heading)
        w.append(g.data + penalty)
    states = sparse.csr_matrix(
        (np.concatenate(w), (np.concatenate(u), np.concatenate(v))),
        shape=(8 * n * n, 8 * n * n),
    )
    cost, prev, _ = dijkstra(
        states, indices=core * 8 + np.arange(8), min_only=True, return_predecessors=True
    )

    def trace(i):
        j = i * 8 + int(cost[i * 8 : i * 8 + 8].argmin())
        cells = [i]
        while cells[-1] != core:
            j = int(prev[j])
            if j < 0:
                raise ValueError("Gateway cannot be reached with 45/90 degree turns")
            cells.append(j // 8)
        return cells

    return trace


def networks(plan):
    routes = plan.routes
    n = len(plan.layers["urban"]) // 2
    core = plan.nodes[0]["cell"]
    for design in DESIGNS:
        net = nx.Graph()
        stops = set()

        def add(cells, service, stops=stops, net=net):
            stops.update([cells[0], cells[-1]])
            for i, j in itertools.pairwise(cells):
                if not net.has_edge(i, j):
                    net.add_edge(i, j, services=[])
                net[i][j]["services"].append(service)

        for i, r in enumerate(routes):
            mode = "rail" if r["mode"] in ("freight", "intercity") else r["mode"]
            if mode == design.mode:
                add(r["cells"], i)
        if design.mode == "rail" and net:
            # Join the internal ends of external service stubs to a common
            # trunk. Stop at the first existing rail node to avoid duplicates.
            net.add_node(core)
            while not nx.is_connected(net):
                trunk = sorted(nx.node_connected_component(net, core))
                d, prev, _ = dijkstra(
                    plan.terrain_graph,
                    indices=trunk,
                    min_only=True,
                    return_predecessors=True,
                )
                candidates = sorted(set(net) - set(trunk))
                cells = [min(candidates, key=lambda i: d[i])]
                while cells[-1] not in trunk:
                    j = int(prev[cells[-1]])
                    if j < 0:
                        raise ValueError("Disconnected railway reservation")
                    cells.append(j)
                add(cells, -10000 - len(stops))
        if design.mode == "highway":
            # Continue external reservations to the core over the same screened lattice.
            trace = arterial(plan.terrain_graph, core, n)
            for node in plan.nodes:
                if node["kind"] not in ("rail_gate", "road_gate"):
                    continue
                cells = trace(node["cell"])
                add(cells, -1 - node["id"])
        if net:
            yield design, stops, list(chains(net, stops)), n


def resample(points, step):
    p = np.asarray(points, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.linspace(0, d[-1], max(2, int(np.ceil(d[-1] / step)) + 1))
    return np.column_stack([np.interp(s, d, v) for v in p.T])


class Corridor:
    def __init__(self, a, terrain_graph):
        self.n = len(a["urban"])
        # Each long lattice edge has two dry banks. Permit curves only near those spans.
        bank = np.zeros_like(a["urban"])
        g = terrain_graph.tocoo()
        n = self.n // 2
        for i, j in zip(g.row, g.col):
            if i >= j or max(abs(i % n - j % n), abs(i // n - j // n)) < 2:
                continue
            y, x = divmod(i, n)
            v, u = divmod(j, n)
            bank[2 * y : 2 * v + 2, 2 * x : 2 * u + 2] = True
        wet = a["river"] | a["canal"] | a["margin"]
        forbidden = a["protected"] | a["ocean"] | a["lake"] | (wet & ~bank)
        self.clearance = nd.distance_transform_edt(~forbidden) * 24
        self.wet = wet
        self.protected = forbidden

    def ok(self, p, width):
        # Conservative buffer using distance from the center of the nearest blocked cell.
        q = resample(p, 5)
        ij = index(q, self.n, 24)
        if self.protected[ij].any():
            return False
        close = self.clearance[ij] < width / 2 + 36
        if not close.any():
            return True
        v = q[close]
        r = width / 2 + 2.51
        for dx, dy in itertools.product((-1, 0, 1), repeat=2):
            cell = np.floor(v / 24) + [dx, dy]
            centers = cell * 24 + 12
            ds = np.maximum(abs(v - centers) - 12, 0)
            if np.any(
                self.protected[index(centers, self.n, 24)]
                & (np.sum(ds * ds, axis=1) < r * r)
            ):
                return False
        return True

    def simplify(self, raw, design):
        # Prefer long tangents. Highways retain octilinear headings.
        points = [raw[0]]
        i = 0
        while i < len(raw) - 1:
            for j in range(len(raw) - 1, i, -1):
                v = raw[j] - raw[i]
                if design.mode == "highway" and v[0] * v[1] and abs(v[0]) != abs(v[1]):
                    continue
                length = np.linalg.norm(v)
                dev = (
                    abs(
                        (raw[i:j, 0] - raw[i, 0]) * v[1]
                        - (raw[i:j, 1] - raw[i, 1]) * v[0]
                    )
                    / length
                )
                if dev.max() > (
                    0
                    if design.mode == "highway"
                    else 300
                    if design.mode == "rail"
                    else 144
                ):
                    continue
                if self.ok(raw[[i, j]], design.width):
                    break
            else:
                raise ValueError("Insufficient right of way")
            points.append(raw[j])
            i = j
        return np.array(points)

    def fit(self, raw, design):
        pts = self.simplify(raw, design)
        out = [pts[0]]
        radii = []
        for p, q, r in zip(pts, pts[1:], pts[2:]):
            a, b = q - p, r - q
            u, v = a / np.linalg.norm(a), b / np.linalg.norm(b)
            angle = np.arccos(np.clip(u @ v, -1, 1))
            if angle < 1e-6:
                continue
            tangent = np.tan(angle / 2)
            radius = min(
                design.radius,
                0.49 * min(np.linalg.norm(a), np.linalg.norm(b)) / tangent,
            )
            sign = np.sign(u[0] * v[1] - u[1] * v[0])
            normal = sign * np.array([-u[1], u[0]])
            for _ in range(12):
                center = q - u * radius * tangent + normal * radius
                t = np.linspace(0, angle, max(4, int(np.ceil(radius * angle / 2)) + 1))
                arc = center + radius * (
                    np.outer(np.sin(t), u) - np.outer(np.cos(t), normal)
                )
                if self.ok(arc, design.width):
                    break
                radius *= 0.7
            else:
                raise ValueError("Unable to round a bend inside its reservation")
            out.extend(arc)
            radii.append(float(radius))
        out.append(pts[-1])
        curve = resample(out, 3)
        if not self.ok(curve, design.width) or not LineString(curve).is_simple:
            raise ValueError("Unsafe curve fit")
        return curve, min(radii, default=None)
