"""Stage 3 implementation. Uses the Stage 1 grid and Stage 2 node IDs."""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
from scipy import ndimage as nd
from scipy import sparse

from citygen.geography import Geography, GeographyConfig
from citygen.geography.validation import validate

from .canals import CanalEnvelope
from .earth import drainage_crossings, enlarge, finish, pier_routes, prepare
from .layout import DESIGNS, index, xy
from .profiles import align


@dataclass(frozen=True)
class InfrastructureConfig:
    grading: float = 1.0
    canal_depth: float = 2.5
    canal_width: float = 18.0
    pier_spacing: float = 42.0
    review_height: float = 45.0
    station_spacing: float = 900.0

    def __post_init__(self):
        if not 0 <= self.grading <= 1 or not all(
            np.isfinite(v) and v > 0
            for key, v in asdict(self).items()
            if key != "grading"
        ):
            raise ValueError("Check grading fraction and positive design parameters")


def load_plan(region, regional):
    source = Path(region)
    root = Path(regional)
    meta = json.loads((root / "metadata.json").read_text())
    info = json.loads((source / "metadata.json").read_text())
    if (
        info["config"] != meta["geography"]
        or "parent_size_m" in info["stats"]
        or meta["version"] != 1
    ):
        raise ValueError("Mismatched regional geography")
    with np.load(source / "layers.npz") as f:
        layers = {
            k: f[k]
            for k in (
                "elevation",
                "ocean",
                "lake",
                "river",
                "wetland",
                "preserve",
                "rainfall",
                "water_depth",
                "wind_axis",
            )
        }
    g = Geography(GeographyConfig(**info["config"]), layers, info["stats"])
    g.freeze()
    net = json.loads((root / "network.json").read_text())
    with np.load(root / "layers.npz") as f:
        a = {
            k: f[k]
            for k in (
                "urban",
                "grade_target",
                "river",
                "lake",
                "ocean",
                "canal",
                "protected",
                "margin",
                "intensity",
            )
        }
    n = len(a["urban"])
    features = json.loads((root / "plan.geojson").read_text())["features"]
    canals = []
    for f in features:
        if f["properties"]["feature"] == "canal":
            points = np.array(f["geometry"]["coordinates"])
            canals.append(np.column_stack(index(points, n, 24)))
    return SimpleNamespace(
        **net,
        layers=a,
        canals=canals,
        geography=g,
        origin=meta["detail_origin_sw_m"],
        terrain_graph=sparse.load_npz(root / "terrain_48m.npz"),
    )


def build_graph(model):
    # Modal endpoint IDs remain separate at interchanges. Vertical connectors
    # are explicit edges, so mere plan-view intersections never create transfers.
    graph = nx.Graph()
    designs = {s.mode: s for s in DESIGNS}
    plan = model.plan
    anchors = {r["cell"]: r for r in plan.nodes}
    n = len(plan.layers["urban"]) // 2
    stations = []
    for i, r in enumerate(model.sections):
        mode = r["mode"]
        p = r["points"]
        z = r["height"]
        s = r["length"]
        speed = designs[mode].speed
        if r["radius"] is not None:
            speed = min(speed, 3.6 * np.sqrt(1.05 * r["radius"]))
        r["speed"] = float(speed)
        a = f"{mode}/{r['start']}"
        b = f"{mode}/{r['end']}"
        ids = [(a, 0)]
        if mode in ("metro", "tram"):
            spacing = model.config.station_spacing * (0.65 if mode == "tram" else 1)
            grade = abs(np.gradient(z, s))
            for t in np.arange(spacing, s[-1] - 0.45 * spacing, spacing):
                # Place additional platform candidates only on shallow grades.
                ok = np.flatnonzero(
                    (abs(s - t) < 0.24 * spacing)
                    & (grade < 0.008)
                    & (r["structure"] != 3)
                )
                if len(ok):
                    ids.append(
                        (f"stop/{i}/{len(ids)}", int(ok[abs(s[ok] - t).argmin()]))
                    )
        ids.append((b, len(p) - 1))
        for j, (key, k) in enumerate(ids):
            graph.add_node(key, xyz=[*map(float, p[k]), float(z[k])], mode=mode)
            if key.startswith("stop/"):
                stations.append(key)
            if j:
                u, t = ids[j - 1]
                dist = float(
                    np.hypot(np.diff(s[t : k + 1]), np.diff(z[t : k + 1])).sum()
                )
                graph.add_edge(
                    u,
                    key,
                    section=i,
                    metres=dist,
                    minutes=dist * 0.06 / speed
                    + (0.45 if mode in ("rail", "metro", "tram") else 0),
                )
    for cell, node in anchors.items():
        x, y = xy(cell, n)
        h = float(
            model.layers["elevation"][
                index(np.array([x, y]), len(model.layers["elevation"]), model.step)
            ]
        )
        key = f"hub/{node['id']}"
        graph.add_node(key, xyz=[x, y, h], mode="hub")
        for mode in designs:
            other = f"{mode}/{cell}"
            if other not in graph:
                continue
            dz = abs(graph.nodes[other]["xyz"][2] - h)
            graph.add_edge(key, other, section=-1, metres=dz, minutes=0.65 + dz / 90)
            if mode in ("rail", "metro", "tram"):
                stations.append(other)
    for pier in model.piers:
        u = f"hub/{pier['gateway']}"
        v = f"dock/{pier['gateway']}"
        distance = float(np.linalg.norm(np.diff(pier["points"], axis=0), axis=1).sum())
        graph.add_node(v, mode="dock", xyz=[*map(float, pier["points"][-1]), 5.0])
        graph.add_edge(u, v, section=-2, metres=distance, minutes=distance / 80)
    if not nx.is_connected(graph):
        raise ValueError("Unconnected physical network")
    model.graph = graph
    model.stations = sorted(set(stations))
    model.paths = {}
    times = {}
    for key, (costs, paths) in nx.all_pairs_dijkstra(graph, weight="minutes"):
        times[key] = costs
        model.paths[key] = paths
    model.times = times


class Infrastructure:
    @classmethod
    def generate(cls, plan, config=None):
        start = time.perf_counter()
        model = cls()
        model.plan = plan
        model.config = c = config or InfrastructureConfig()
        g = plan.geography
        model.step = step = g.config.resolution_m
        if step > 6 or 24 % step:
            raise ValueError(
                "Use a Stage 1 region at 6 m spacing or finer, dividing 24 m"
            )
        if not {"rainfall", "water_depth", "wind_axis"} <= g.layers.keys():
            raise ValueError(
                "Supply complete geography or use load_plan with both export directories"
            )
        z, protected, fixed, canal, model.channels = prepare(plan, g, c)
        wet = (
            enlarge(
                plan.layers["river"] | plan.layers["margin"] | plan.layers["canal"],
                int(24 / step),
            )
            | canal
        )
        model.sections = align(
            plan,
            z,
            step,
            wet,
            np.maximum(z, g.layers["elevation"] + g.layers["water_depth"]),
            CanalEnvelope(canal, z, step, c.canal_depth),
        )
        model.piers = pier_routes(plan)
        model.layers = a = finish(plan, g, z, fixed, canal, model.sections, c)
        model.conduits = drainage_crossings(a, step)
        a["water_depth"][canal] = np.maximum(
            a["water_depth"][canal], a["conditioned"][canal] - z[canal]
        )
        a["pier"] = np.zeros_like(canal)
        for pier in model.piers:
            a["pier"][index(pier["points"], len(z), step)] = True
        a["stations"] = np.zeros_like(canal)
        build_graph(model)
        for key in model.stations:
            p = np.array(model.graph.nodes[key]["xyz"][:2])
            a["stations"][index(p, len(z), step)] = True
        if np.any(a["pier"] & protected & ~g.layers["ocean"]):
            raise ValueError("Protected pier approach")
        model.stats = model.validate()
        model.stats["generation_s"] = time.perf_counter() - start
        return model

    def validate(self):
        g = self.plan.geography
        a = self.layers
        hydro = validate(
            {
                **a,
                "ocean": g.layers["ocean"],
                "rainfall": g.layers["rainfall"],
                "wind_axis": g.layers["wind_axis"],
            },
            g.config,
        )
        designs = {s.mode: s for s in DESIGNS}
        by_mode = {}
        warnings = []
        min_clearance = np.inf
        for i, r in enumerate(self.sections):
            h = r["height"]
            p = r["points"]
            s = r["length"]
            dz = h - r["ground"]
            grade = float(np.max(abs(np.diff(h) / np.diff(s))))
            mode = r["mode"]
            design = designs[mode]
            if grade > design.grade + 1e-5:
                raise ValueError(f"Grade exceeded on section {i}")
            if r["radius"] and r["radius"] < design.radius - 1e-3:
                warnings.append(
                    {"section": i, "review": "tight curve", "radius_m": r["radius"]}
                )
            for label, v in [("high structure", dz), ("deep bore", -dz)]:
                if v.max() > self.config.review_height:
                    warnings.append(
                        {"section": i, "review": label, "metres": float(v.max())}
                    )
            for other in self.sections[:i]:
                if other["mode"] == mode:
                    continue
                d, j = other["tree"].query(p)
                near = d <= (other["width"] + r["width"]) / 2
                if near.any():
                    gap = float(abs(h - other["height"][j])[near].min())
                    min_clearance = min(min_clearance, gap)
                    if gap < 7.99:
                        raise ValueError("Vertical clearance failure")
            row = by_mode.setdefault(
                mode, {"length_m": 0, "max_grade": 0, "sections": 0}
            )
            row["length_m"] += float(s[-1])
            row["sections"] += 1
            row["max_grade"] = max(row["max_grade"], grade)
        if np.any(a["canal"] & (a["surface"] | a["supports"] | a["portals"])):
            raise ValueError("Unseparated crossing on excavated canal")
        if np.any((a["cut"] + a["fill"])[g.layers["preserve"] | g.layers["ocean"]]):
            raise ValueError("Harbor changed")
        for key in ("bridge", "tunnel", "viaduct", "surface"):
            if np.any(
                a[key] & enlarge(self.plan.layers["protected"], int(24 / self.step))
            ):
                raise ValueError("Protected right of way")
        return {
            "by_mode": by_mode,
            "hydrology": hydro,
            "minimum_modal_gap_m": min_clearance
            if np.isfinite(min_clearance)
            else None,
            "cut_m3": float(a["cut"].sum(dtype=float) * self.step**2),
            "fill_m3": float(a["fill"].sum(dtype=float) * self.step**2),
            "culvert_candidates": len(self.conduits),
            "stations": len(self.stations),
            "canals": sum(r["built"] for r in self.channels),
            "piers": len(self.piers),
            "deferred_piers": len(self.plan.approaches) - len(self.piers),
            "culvert_sites": nd.label(a["culvert_review"], np.ones((3, 3), bool))[1],
            "reviews": warnings,
        }

    def path(self, i, j):
        u, v = f"hub/{i}", f"hub/{j}"
        return self.times[u][v], self.paths[u][v]

    def export(self, path):
        from .export import export

        export(self, path)
