"""Stage 5. Fit local streets and walking alleys between district streets."""

import json
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import networkx as nx
import numpy as np
import shapely as sh
from PIL import Image
from scipy import ndimage as nd
from shapely.geometry import shape


@dataclass(frozen=True)
class LocalConfig:
    seed: int = 7
    spacing: float = 56
    approach: float = 35
    max_run: float = 320
    one_way: float = 0.4
    density: float = 1

    def __post_init__(self):
        if not (
            self.seed >= 0
            and self.spacing >= 20
            and self.approach >= 15
            and 80 <= self.max_run <= 600
            and 0 <= self.one_way <= 1
            and 0 <= self.density <= 2
        ):
            raise ValueError("Invalid local street parameters")


def read_stage(root):
    path = Path(root)
    archive = zipfile.ZipFile(path) if path.is_file() else None

    def read(name):
        return archive.read(name) if archive else (path / name).read_bytes()

    try:
        meta = json.loads(read("metadata.json"))
        if meta["transform"][:5] != [6, 0, 0, 0, -6]:
            raise ValueError("Expected a north-up Stage 4 region at 6 m")
        layers = {}
        for name in [
            "fixed",
            "canal",
            "water",
            "protected",
            "urban",
            "plot_id",
            "elevation",
            "road",
            "street_id",
            "orientation",
        ]:
            v = np.array(Image.open(BytesIO(read(f"layers/{name}.png"))))
            if name == "elevation":
                r = meta["layers"][name]
                v = v.astype("f") * r["png_scale"] + r["png_offset"]
            layers[name] = v
        g = nx.Graph()
        data = json.loads(read("graph.json"))
        g.add_nodes_from(data["nodes"].items())
        for edge in data["edges"]:
            g.add_edge(edge.pop("u"), edge.pop("v"), **edge)
        feats = json.loads(read("districts.geojson"))["features"]
        return meta, layers, g, feats
    finally:
        if archive:
            archive.close()


def walking(g):
    stations = [
        k for k, r in g.nodes(data=True) if r["mode"] in ("tram", "rail", "metro")
    ]
    return (
        nx.multi_source_dijkstra_path_length(
            g,
            stations,
            weight=lambda u, v, d: d.get(
                "walk", d["minutes"] if d.get("section") == -1 else None
            ),
        )
        if stations
        else {}
    )


def xyz(line, s):
    return np.array(line.interpolate(float(s)).coords[0])


def angle(line, s):
    x, y = (xyz(line, s + 4) - xyz(line, max(0, s - 4)))[:2]
    return np.degrees(np.arctan2(y, x))


def pixels(points, n):
    x, y = np.floor(points.T / 6).astype(int)
    return (n - 1 - y).clip(0, n - 1), x.clip(0, n - 1)


class LocalPlan:
    def __init__(self, root, config=None):
        self.meta, self.a, self.graph, features = read_stage(root)
        self.c = config or LocalConfig(seed=self.meta["config"]["seed"])
        self.roads = []
        self.lines = []
        self.plots = {}
        self.uses = {}
        self.doors = []
        for f in features:
            r = f["properties"]
            if r["feature"] == "street":
                if r["id"] != len(self.lines):
                    raise ValueError("Street order mismatch")
                self.lines.append(shape(f["geometry"]))
                self.roads.append(r)
            if r["feature"] == "terrace":
                self.plots[r["id"]] = shape(f["geometry"])
                self.uses[r["id"]] = r["use"]
                if r.get("entrance"):
                    self.doors.append(r["entrance"])
        self.lines = np.array(self.lines)
        self.tree = sh.STRtree(self.lines)
        self.doors = sh.STRtree(sh.points(self.doors))
        self.n = len(self.a["urban"])
        self.stops = []
        self.blocked = np.logical_or.reduce(
            [self.a[k] for k in ("fixed", "water", "protected", "canal")]
        ) | ~self.a["urban"].astype(bool)
        self.clear = nd.distance_transform_edt(~self.blocked) * 6
        for r, line in zip(self.roads, self.lines):
            self.stops.append(
                np.array(
                    [
                        line.project(sh.Point(self.graph.nodes[k]["xyz"]))
                        for k in r["nodes"]
                    ]
                )
            )
        self.before = walking(self.graph)
        self.routes = []
        self.reserved = {}

    def candidates(self):
        # Fan out from existing interior access nodes. Stop at the first road.
        c = self.c
        rays = []
        keys = []
        for i, (r, line, stops) in enumerate(zip(self.roads, self.lines, self.stops)):
            if r["kind"] == "incline":
                continue
            for u, s in zip(r["nodes"], stops):
                if min(s, line.length - s) < c.approach:
                    continue
                p = xyz(line, s)[:2]
                normal = round(angle(line, s) / 15) * 15 + 90
                for turn in (0, -15, 15, 180, 165, 195):
                    t = np.radians(normal + turn)
                    d = np.array([np.cos(t), np.sin(t)])
                    rays.append([p + d * 0.1, p + d * c.max_run])
                    keys.append((i, u, s, p))
        if not rays:
            return
        rays = sh.linestrings(rays)
        a, b = self.tree.query(rays, predicate="intersects")
        hits = sh.intersection(rays[a], self.lines[b])
        dist = sh.distance(sh.get_point(rays[a], 0), hits)
        order = np.lexsort((b, dist, a))
        for j in order[np.r_[True, np.diff(a[order]) != 0]] if len(order) else []:
            i, u, s, p = keys[a[j]]
            k = int(b[j])
            if (
                i == k
                or dist[j] < 66
                or hits[j].geom_type != "Point"
                or self.roads[k]["kind"] == "incline"
            ):
                continue
            line = self.lines[k]
            t = line.project(hits[j])
            if min(t, line.length - t) < c.approach:
                continue
            q = xyz(line, t)
            vec = q[:2] - p
            bearing = np.degrees(np.arctan2(vec[1], vec[0]))
            if abs((angle(line, t) - bearing) % 180 - 90) > 32:
                continue
            length = float(np.linalg.norm(vec))
            start = np.array(self.graph.nodes[u]["xyz"])
            grade = abs(q[2] - start[2]) / length
            if grade > 0.083:
                continue
            sample = np.linspace(start, q, int(length / 2) + 2)
            ij = pixels(sample[:, :2], self.n)
            clearance = self.clear[ij].min() - 5.4
            if clearance < 2:
                continue
            ids = self.a["plot_id"][ij]
            touched = np.unique(ids[ids > 0])
            if len(touched) == 0 or np.mean(ids > 0) < 0.32:
                continue
            mid = ids > 0
            relief = np.abs(self.a["elevation"][ij][mid] - sample[mid, 2])
            if relief.max() > 3:
                continue
            corridor = sh.LineString([p, q[:2]])
            if len(self.doors.query(corridor, predicate="dwithin", distance=3)):
                continue
            near = self.tree.query(corridor, predicate="dwithin", distance=24)
            if any(
                h not in (i, k)
                and self.lines[h].distance(corridor) < self.roads[h]["width"] / 2 + 5
                for h in near
            ):
                continue
            # Reward common plot boundaries, limiting loss of building land.
            widths = [self.plots[int(h)].boundary for h in touched]
            seam = np.mean(
                sh.distance(sh.points(sample[mid, :2]), sh.union_all(widths)) < 5
            )
            use = self.uses[int(ids[mid][len(ids[mid]) // 2])]
            rank = {
                "core": 1.45,
                "dense": 1.35,
                "business": 1.25,
                "periphery": 0.64,
                "hillside": 0.67,
                "logistics": 0.85,
            }.get(use, 1)
            local = (
                clearance >= 5
                and grade <= 0.065
                and relief.max() < 1.8
                and length > 100
                and not len(self.doors.query(corridor, predicate="dwithin", distance=6))
            )
            width = 10 if local else 4
            yield {
                "start": u,
                "from_road": i,
                "to_road": k,
                "s": s,
                "t": t,
                "width": width,
                "grade": float(grade),
                "length": length,
                "geom": sh.LineString([start, q]),
                "use": use,
                "quality": float(rank * (1 + 0.7 * seam) / (1 + relief.mean() * 0.3)),
                "bearing": float(bearing % 360),
            }

    def _neighbors(self, k, t):
        stops = self.stops[k]
        nodes = self.roads[k]["nodes"]
        j = np.searchsorted(stops, t)
        return [(nodes[h], abs(t - stops[h])) for h in (j - 1, j)]

    def _split(self, k, t, end):
        (u, x), (v, y) = self._neighbors(k, t)
        if min(x, y) < 1e-6:
            return u if x < y else v
        g = self.graph
        name = f"local/{len(self.routes)}"
        attrs = g[u][v]
        if attrs.get("road") != k:
            raise ValueError("Ambiguous parent edge")
        g.remove_edge(u, v)
        g.add_node(name, mode="street", xyz=list(end))
        for key, run in [(u, x), (v, y)]:
            data = attrs.copy()
            for field in ("walk", "minutes", "metres"):
                data[field] *= run / (x + y)
            g.add_edge(key, name, **data)
        j = np.searchsorted(self.stops[k], t)
        self.stops[k] = np.insert(self.stops[k], j, t)
        self.roads[k]["nodes"].insert(j, name)
        return name

    def select(self):
        rng = np.random.default_rng(self.c.seed)
        proposals = list(self.candidates())
        self.count = len(proposals)
        if not proposals:
            return
        lines = np.array([p["geom"] for p in proposals])
        tree = sh.STRtree(lines)
        blocked = set()

        # Rank by current travel saved. Recheck the detour after earlier insertions.
        def gain(r):
            cost = r["length"] / 78 + r["grade"] * r["length"] / 60
            times = nx.single_source_dijkstra_path_length(
                self.graph, r["start"], cutoff=cost * 3, weight="walk_cost"
            )
            old = min(
                times.get(key, 3 * cost) + gap / 78
                for key, gap in self._neighbors(r["to_road"], r["t"])
            )
            return min(3, old / cost) - 1

        for u, v, e in self.graph.edges(data=True):
            e["walk_cost"] = e.get(
                "walk", e["minutes"] if e.get("section") == -1 else float("inf")
            )
        scores = [gain(r) * r["quality"] * rng.uniform(0.9, 1.1) for r in proposals]
        for j in np.argsort(-np.array(scores)):
            if j in blocked:
                continue
            r = proposals[j]
            if self.c.density == 0 or gain(r) * r["quality"] < 0.55 / self.c.density:
                continue
            line = r["geom"]
            width = r["width"]
            footprint = line.buffer(width / 2, cap_style="flat")
            # Reject cuts that would leave unusable fragments or sliver lots.
            edits = {}
            for ix in self.plot_tree.query(footprint, predicate="intersects"):
                key = self.plot_ids[ix]
                old = self.reserved.get(key, self.plots[key])
                pieces = sh.get_parts(old.difference(footprint))
                pieces = pieces[sh.area(pieces) > 1]
                if (
                    len(pieces) == 0
                    or min(sh.area(pieces)) < 360
                    or sum(sh.area(pieces)) < 0.74 * self.plots[key].area
                ):
                    break
                edits[key] = sh.union_all(pieces)
            else:
                dest = self._split(r["to_road"], r["t"], line.coords[-1])
                self.reserved.update(edits)
                u = r["start"]
                oneway = width == 10 and rng.random() < self.c.one_way
                r.update(
                    end=dest,
                    kind="alley" if width == 4 else "local",
                    one_way=bool(oneway),
                    id=len(self.routes),
                )
                walk = r["length"] * (1 / 78 + r["grade"] / 60)
                self.graph.add_edge(
                    u,
                    dest,
                    kind=r["kind"],
                    local_id=r["id"],
                    walk=walk,
                    walk_cost=walk,
                    minutes=walk,
                    metres=r["length"],
                )
                self.routes.append(r)
                blocked.update(
                    tree.query(line, predicate="dwithin", distance=self.c.spacing)
                )
        for _, _, e in self.graph.edges(data=True):
            e.pop("walk_cost", None)

    def generate(self):
        self.plot_ids = list(self.plots)
        self.plot_tree = sh.STRtree(list(self.plots.values()))
        self.select()
        # Directed delivery network is independent of the two-way pedestrian graph.
        self.delivery = nx.DiGraph()
        for u, v, e in self.graph.edges(data=True):
            if "road" in e and e["kind"] != "incline":
                for x, y in ((u, v), (v, u)):
                    self.delivery.add_edge(x, y, minutes=e["minutes"], road=e["road"])
        components = {
            key: i
            for i, group in enumerate(nx.weakly_connected_components(self.delivery))
            for key in group
        }
        for r in self.routes:
            if r["kind"] == "alley":
                continue
            u, v = r["start"], r["end"]
            r["one_way"] = r["one_way"] and components[u] == components[v]
            self.delivery.add_edge(u, v, minutes=r["length"] / 250, local_id=r["id"])
            if not r["one_way"]:
                self.delivery.add_edge(
                    v, u, minutes=r["length"] / 250, local_id=r["id"]
                )
        self.after = walking(self.graph)
        keys = [k for k in self.before if k.startswith("bench/")]
        saved = np.array([self.before[k] - self.after[k] for k in keys])
        if len(keys) and saved.min() < -1e-6:
            raise ValueError("A walking route got longer")
        self.stats = {
            "candidates": self.count,
            "local": sum(r["width"] == 10 for r in self.routes),
            "alleys": sum(r["width"] == 4 for r in self.routes),
            "one_way": sum(r["one_way"] for r in self.routes),
            "length_km": sum(r["length"] for r in self.routes) / 1000,
            "affected_plots": len(self.reserved),
            "land_used_m2": sum(
                self.plots[i].area - q.area for i, q in self.reserved.items()
            ),
            "reachable_before": len(keys),
            "faster_by_30s": int(sum(saved >= 0.5)),
            "within15": [
                int(sum(t <= 15 for k, t in times.items() if k.startswith("bench/")))
                for times in (self.before, self.after)
            ],
        }
        return self
