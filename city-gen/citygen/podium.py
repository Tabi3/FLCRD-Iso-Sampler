"""Stage 6. Two-sided inhabited podiums over district streets."""

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import networkx as nx
import numpy as np
import shapely as sh
from shapely.geometry import shape

from .local import pixels, read_stage


@dataclass(frozen=True)
class DeckConfig:
    seed: int = 7
    limit: int = 64
    spacing: float = 120
    lift: float = 22
    variation: float = 10
    shade_weight: float = 1
    min_bearing: float = 0.21
    reach: float = 37
    roll_grade: float = 0.065
    walk_radius: float = 100

    def __post_init__(self):
        if not (
            self.seed >= 0
            and self.limit >= 0
            and self.spacing >= 0
            and 16 <= self.lift <= 40
            and 0 <= self.variation <= 20
            and 0 <= self.shade_weight <= 5
            and 0.1 <= self.min_bearing <= 0.6
            and 10 <= self.reach <= 60
            and 0.06 <= self.roll_grade <= 0.08
            and 0 <= self.walk_radius <= 250
        ):
            raise ValueError("Invalid podium controls")


def load_local(path):
    path = Path(path)
    names = ["summary.json", "local.geojson", "walk.json", "delivery.json"]
    if path.is_dir():
        return [json.loads((path / f).read_text()) for f in names]
    with ZipFile(path) as z:
        return [json.loads(z.read(f)) for f in names]


def frame(mid, angle):
    co, si = np.cos(angle), np.sin(angle)

    def xy(x, y):
        return mid + np.array([x * co - y * si, x * si + y * co])

    def box(x, y, w, h):
        return sh.Polygon(
            [
                xy(x + u * w / 2, y + v * h / 2)
                for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
        )

    return xy, box


def offsets(latitude):
    # Equinox sun at 09, 12, 15 local solar time. East and north shadow per metre.
    lat = np.radians(latitude)
    return np.array(
        [[np.tan(np.radians(h)) / np.cos(lat), np.tan(lat)] for h in (-45, 0, 45)]
    )


def connect(p, site, i):
    xy, _ = frame(site["mid"], site["angle"])
    half, row, z = site["half"], site["row"], site["z"]
    taps = site["pair"]
    prefix = f"deck/{i}/"

    def node(key, point, height=z):
        name = prefix + key
        for graph in (p.walk, p.delivery):
            graph["nodes"][name] = {"mode": "podium", "xyz": [*point, height]}
        return name

    def link(u, v, kind):
        a, b = [np.asarray(p.walk["nodes"][k]["xyz"]) for k in (u, v)]
        distance = float(np.linalg.norm(a - b))
        lift = kind == "lift"
        info = {"kind": kind, "deck": i, "metres": distance}
        p.walk["edges"].append(
            dict(
                u=u,
                v=v,
                minutes=distance / (70 if lift else 78) + (0.45 if lift else 0),
                **info,
            )
        )
        for x, y in ((u, v), (v, u)):
            p.delivery["edges"].append(
                dict(
                    u=x,
                    v=y,
                    minutes=distance / (45 if lift else 120) + (0.9 if lift else 0),
                    **info,
                )
            )
        p.transport.add_edge(u, v, weight=p.walk["edges"][-1]["minutes"])

    start = len(p.walk["edges"])
    centers = []
    for j, (_, point, ground, side) in enumerate(site["lifts"]):
        bottom = node(f"lobby/{j}", point, ground)
        link(taps[j], bottom, "approach")
        center = node(f"spine/{j}", xy(side * half, 0))
        centers.append(center)
        for k, sign in enumerate((-1, 1)):
            pt = xy(side * half, sign * (row - 6))
            entry = node(f"lot/{2 * j + k}", pt)
            link(center, entry, "deck_service")
            if np.linalg.norm(pt - point) < 0.001:
                link(bottom, entry, "lift")
    link(*centers, "deck_service")
    return p.walk["edges"][start:]


class Podiums:
    def __init__(self, districts, local, config=DeckConfig()):
        self.c = config
        self.meta, self.a, source, features = read_stage(districts)
        info, data, self.walk, self.delivery = load_local(local)
        if info["source"] != self.meta["config"] or any(
            self.walk["nodes"].get(k, {}).get("xyz") != v["xyz"]
            for k, v in source.nodes(data=True)
        ):
            raise ValueError("Stage input mismatch")
        self.n = len(self.a["road"])
        self.offsets = offsets(self.meta["source"]["latitude"])
        self.sites = []
        self.roads = []
        self.districts = {}
        self.plots = {}
        self.connections = {}
        obstacles = []
        for f in features:
            r = f["properties"]
            kind = r["feature"]
            if kind == "street":
                line = shape(f["geometry"])
                self.roads.append((r, line))
                obstacles.append(line.buffer(r["width"] / 2 + 2))
            elif kind == "district":
                self.districts[r["id"]] = r
            elif kind == "terrace":
                self.plots[r["id"]] = shape(f["geometry"])
            elif kind == "connection":
                self.connections[frozenset((r["start"], r["end"]))] = shape(
                    f["geometry"]
                )
                obstacles.append(
                    shape(f["geometry"]).buffer(5 if r["kind"] == "ramp" else 1.8)
                )
        self.local = []
        self.routes = []
        replaced = set()
        for f in data["features"]:
            r = f["properties"]
            if r["feature"] == "remaining_site":
                key = r["parent"]
                if key not in replaced:
                    self.plots[key] = sh.Polygon()
                self.plots[key] = self.plots[key].union(shape(f["geometry"]))
                replaced.add(key)
            elif r["feature"] == "route":
                self.routes.append(shape(f["geometry"]))
            elif r["feature"] == "pavement":
                polygon = shape(f["geometry"])
                self.local.append(polygon)
                obstacles.append(polygon.buffer(2))
        self.blocks = sh.STRtree(obstacles)
        self.street_tree = sh.STRtree([v for r, v in self.roads])
        self.route_tree = sh.STRtree(self.routes)
        self.local_tree = sh.STRtree(self.local)
        self.land = sh.STRtree(list(self.plots.values()))
        self.plot_keys = list(self.plots)
        self.hard = np.logical_or.reduce(
            [self.a[k] for k in ("fixed", "protected", "water", "canal")]
        )
        self.transport = nx.Graph()
        for e in self.walk["edges"]:
            self.transport.add_edge(e["u"], e["v"], weight=e["minutes"])
        stops = [
            k
            for k, r in self.walk["nodes"].items()
            if r["mode"] in ("metro", "tram", "rail") and k in self.transport
        ]
        self.times = (
            nx.multi_source_dijkstra_path_length(self.transport, stops, weight="weight")
            if stops
            else {}
        )
        self.taps = set()
        for f in data["features"]:
            r = f["properties"]
            if r["feature"] == "route":
                self.taps.update([r["start"], r["end"]])

    def grid(self, deck, pad=0):
        a, b, c, d = deck.bounds
        n = self.n
        y, x = np.mgrid[
            max(0, n - int((d + pad) / 6) - 1) : min(n, n - int((b - pad) / 6) + 1),
            max(0, int((a - pad) / 6)) : min(n, int((c + pad) / 6) + 1),
        ]
        return y, x, (x + 0.5) * 6, (n - y - 0.5) * 6

    def fit(self, r, pair, rng, adjust=0):
        if not all(u in self.times for u in pair):
            return
        if any(u in self.taps or u not in self.delivery["nodes"] for u in pair):
            return
        pts = np.array([self.walk["nodes"][u]["xyz"] for u in pair])
        vec = pts[1, :2] - pts[0, :2]
        half = np.linalg.norm(vec) / 2
        if half < 21 or half > 38:
            return
        angle = np.round(np.arctan2(*vec[::-1]) * 12 / np.pi) * np.pi / 12
        mid = pts[:, :2].mean(0)
        xy, box = frame(mid, angle)
        if np.linalg.norm(xy(half, 0) - pts[1, :2]) > 3:
            return
        district = self.districts.get(r["district"])
        if not district or district["kind"] in ("periphery", "recreation", "hillside"):
            return
        span = min(36, 2 * half - 8) - (4 if adjust < 0 else 0)
        row = r["width"] / 2 + 21 + adjust
        deck = box(0, 0, 2 * half + span + 6, 2 * row + 32)
        y, x, e, n = self.grid(deck, 6)
        inside = sh.contains_xy(deck, e, n)
        if np.any(self.hard[y, x] & sh.intersects_xy(deck.buffer(4.3), e, n)):
            return
        heights = self.a["elevation"][y, x][inside]
        if np.ptp(heights) > 18:
            return
        base = float(np.median(heights))
        z = float(
            np.ceil(
                max(
                    heights.max() + 12,
                    base + self.c.lift + rng.uniform(-0.5, 1) * self.c.variation,
                )
                / 2
            )
            * 2
        )
        ceiling = float(heights.max())
        for tree in (self.street_tree, self.route_tree):
            for k in tree.query(deck.buffer(18), predicate="intersects"):
                piece = tree.geometries[k].intersection(deck.buffer(18))
                ceiling = max(
                    ceiling,
                    float(sh.get_coordinates(piece, include_z=True)[:, 2].max()),
                )
        if z - 2 - ceiling < 9:
            return
        supports = []
        # Each corner needs a complete occupied wing and a clear path to the street.
        for i, side in enumerate((-1, 1)):
            for sign in (-1, 1):
                wing = None
                for width, depth in [
                    (span, 26),
                    (span - 4, 22),
                    (span - 8, 18),
                    (20, 18),
                ]:
                    for shift in [0, 3, -3]:
                        candidate = box(side * half + shift, sign * row, width, depth)
                        if not deck.covers(candidate) or len(
                            self.blocks.query(candidate, predicate="intersects")
                        ):
                            continue
                        idx = self.land.query(candidate, predicate="intersects")
                        if not len(idx) or not sh.union_all(
                            self.land.geometries[idx]
                        ).covers(candidate):
                            continue
                        wing = candidate
                        break
                    if wing is not None:
                        break
                if wing is None:
                    return
                supports.append(wing)
        bearing = sh.union_all(supports)
        if bearing.area < deck.area * self.c.min_bearing or not bearing.buffer(
            self.c.reach
        ).covers(deck):
            return
        # Opposite lift lobbies allow independent approaches from the two street taps.
        for flip in [1, -1]:
            lifts = []
            for i, side in enumerate((-1, 1)):
                sign = side * flip
                point = xy(side * half, sign * (row - 6))
                core = box(side * half, sign * (row - 6), 6, 6)
                if not bearing.covers(core):
                    break
                approach = sh.LineString([pts[i, :2], point])
                if len(
                    self.local_tree.query(approach, predicate="dwithin", distance=3)
                ):
                    break
                ground = float(self.a["elevation"][pixels(point[None], self.n)][0])
                if abs(ground - pts[i, 2]) > 3 + 0.065 * approach.length:
                    break
                if any(
                    k != r["id"]
                    and self.roads[k][1].distance(approach)
                    < self.roads[k][0]["width"] / 2 + 3
                    for k in self.street_tree.query(approach.buffer(24))
                ):
                    break
                # The entrance can be one short split level inside the supporting building.
                ground = float(
                    np.clip(
                        ground,
                        pts[i, 2] - 0.065 * approach.length,
                        pts[i, 2] + 0.065 * approach.length,
                    )
                )
                lifts.append((core, point, ground, side))
            if len(lifts) == 2:
                break
        else:
            return
        # Leave the middle open for a service spine, light courts and planted strips.
        lots = []
        for wing in supports:
            centroid = np.array(wing.centroid.coords[0])
            delta = centroid - mid
            side = np.sign(delta @ [np.cos(angle), np.sin(angle)])
            sign = np.sign(delta @ [-np.sin(angle), np.cos(angle)])
            has_lift = any(wing.contains(v[0]) for v in lifts)
            low = row - (2 if has_lift else 6)
            # Grow the buildable pad until its bearing overlap or edge reach fails.
            options = []
            for width in [span + 2, span - 2, span - 6, 22]:
                for high in (row + 14, row + 12):
                    pad = box(side * half, sign * (low + high) / 2, width, high - low)
                    if (
                        wing.buffer(9).covers(pad)
                        and pad.intersection(wing).area >= 0.55 * pad.area
                    ):
                        options.append(pad)
            if not options:
                return
            lots.append(max(options, key=lambda pad: pad.area))
        lane = box(0, 0, 2 * half + 8, 8)
        service = sh.union_all(
            [lane]
            + [
                box(side * half, sign * (row - 6) / 2, 8, row - 6)
                for side in (-1, 1)
                for sign in (-1, 1)
            ]
        )
        reserved = sh.union_all([*lots, service, *[v[0] for v in lifts]])
        garden = deck.buffer(-2, join_style=2).difference(
            reserved.buffer(2, join_style=2)
        )
        # Project onto the actual receiving terrain using inverse shadow rays.
        y, x, e, n = self.grid(deck, 80)
        h = z - self.a["elevation"][y, x]
        open_ground = ~sh.contains_xy(bearing, e, n) & (h > 0) & ~self.hard[y, x]
        shade = np.array(
            [
                sh.contains_xy(deck, e - h * dx, n - h * dy) & open_ground
                for dx, dy in self.offsets
            ]
        )
        public = self.a["road"][y, x].astype(bool)
        for k in self.local_tree.query(deck.buffer(80)):
            public |= sh.intersects_xy(self.local[k], e, n)
        shaded = float((shade & public).sum() * 12)
        minutes = min(self.times.get(k, 60) for k in pair)
        use = district["kind"]
        bias = {"core": 2, "business": 1.5, "dense": 1.4, "mixed": 1.15}.get(use, 0.85)
        score = (
            (sum(q.area for q in lots) + self.c.shade_weight * shaded)
            * bias
            * (0.5 + district["intensity"])
            * (0.5 + np.exp(-minutes / 12))
            * rng.uniform(0.86, 1.14)
        )
        return {
            "deck": deck,
            "road": r["id"],
            "angle": float(angle),
            "pair": pair,
            "mid": mid,
            "half": half,
            "row": row,
            "z": z,
            "base": base,
            "supports": supports,
            "service": service,
            "lifts": lifts,
            "lots": lots,
            "garden": garden,
            "use": use,
            "score": float(score),
            "shade": shade,
            "y": y,
            "x": x,
            "public": public,
            "shaded": shaded,
            "clearance": float(z - 2 - ceiling),
        }

    def generate(self):
        from .passive import backup, build

        rng = np.random.default_rng(self.c.seed)
        options = []
        for r, line in self.roads:
            if r["kind"] not in ("arterial", "service", "boulevard", "transit"):
                continue
            nodes = r["nodes"][1:-1]
            for pair in itertools.pairwise(nodes):
                for adjust in (0, -4, 5):
                    q = self.fit(r, pair, rng, adjust)
                    if q:
                        q["backup"] = backup(self, q, frame(q["mid"], q["angle"])[0])
                        if not q["backup"]:
                            continue
                        # Reserve the upper ramp halls and stairs before allocating floor plates.
                        cuts = []
                        for route in q["backup"]:
                            top = route["path"][route["path"][:, 2] >= q["z"] - 5]
                            cut = sh.LineString(top).buffer(route["width"] / 2 + 0.4)
                            cuts.append(cut)
                        q["openings"] = sh.union_all(cuts).intersection(q["deck"])
                        q["garden"] = q["garden"].difference(q["openings"])
                        q["lots"] = [lot.difference(q["openings"]) for lot in q["lots"]]
                        if any(
                            lot.area < 125
                            or lot.intersection(wing).area < 0.55 * lot.area
                            for lot, wing in zip(q["lots"], q["supports"])
                        ):
                            continue
                        options.append(q)
                        break
        self.count = len(options)
        for site in sorted(options, key=lambda q: -q["score"]):
            if len(self.sites) >= self.c.limit:
                break
            if any(
                site["deck"].distance(p["deck"]) <= self.c.spacing for p in self.sites
            ):
                continue
            self.sites.append(site)
            site["links"] = connect(self, site, len(self.sites))
        build(self)
        return self
