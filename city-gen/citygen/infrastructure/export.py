"""Authoritative 3D polylines, routing graph, drainage arrays and sample rasters."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

import networkx as nx
import numpy as np
from scipy import sparse
from shapely.geometry import LineString, Point, mapping

from citygen.regional.export import raster

from .layout import DESIGNS, index, xy
from .profiles import runs

STRUCTURES = ("surface", "viaduct", "tunnel", "bridge")


def vectors(model):
    def feature(shape, kind, **attrs):
        return {
            "type": "Feature",
            "properties": dict(kind=kind, **attrs),
            "geometry": mapping(shape),
        }

    for i, r in enumerate(model.sections):
        xyz = np.column_stack([r["points"], r["height"]])
        yield feature(
            LineString(xyz),
            "alignment",
            section=i,
            mode=r["mode"],
            services=r["services"],
            start=r["start"],
            end=r["end"],
            width_m=r["width"],
            min_radius_m=r["radius"],
            speed_kmh=r["speed"],
        )
        for j, key in enumerate(STRUCTURES):
            for u, v in runs(r["structure"][:-1] == j):
                yield feature(
                    LineString(xyz[u : v + 1]), key, section=i, mode=r["mode"]
                )
        for j in r["supports"]:
            x, y, h = xyz[j]
            z = model.layers["elevation"][
                index(xyz[j, :2], len(model.layers["elevation"]), model.step)
            ]
            yield feature(
                Point(x, y, z),
                "support_candidate",
                section=i,
                deck_m=float(h),
                height_m=float(h - z),
            )
        for j in r["portals"]:
            yield feature(Point(xyz[j]), "portal", section=i)
    for key, data in model.graph.nodes(data=True):
        if key in model.stations or data["mode"] == "hub":
            yield feature(
                Point(data["xyz"]),
                "hub" if data["mode"] == "hub" else "station",
                node=key,
                mode=data["mode"],
            )
    for pipe in model.conduits:
        yield feature(
            LineString(pipe["points"]),
            "culvert_candidate",
            **{k: v for k, v in pipe.items() if k != "points"},
        )
    for ch in model.channels:
        p = ch["points"]
        z = model.layers["elevation"][
            index(p, len(model.layers["elevation"]), model.step)
        ]
        yield feature(LineString(np.column_stack([p, z])), "canal", status=ch["status"])
    for link in model.piers:
        p = link["points"]
        start = model.graph.nodes[f"hub/{link['gateway']}"]["xyz"][2]
        yield feature(
            LineString(np.column_stack([p, np.linspace(start, 5, len(p))])),
            "pier",
            gateway=link["gateway"],
        )
    for lane in model.plan.approaches:
        yield feature(
            LineString(
                [xy(i, len(model.plan.layers["urban"]) // 2) for i in lane["cells"]]
            ),
            "marine_approach",
            gateway=lane["gateway"],
            linked=any(p["gateway"] == lane["gateway"] for p in model.piers),
        )


def export(model, path):
    path = Path(path)
    folder = path / "layers"
    folder.mkdir(parents=True, exist_ok=True)
    a = model.layers
    cfg = model.plan.geography.config
    meta = {
        "version": 1,
        "geography": asdict(cfg),
        "design": asdict(model.config),
        "standards": [asdict(s) for s in DESIGNS],
        "structure_ids": STRUCTURES,
        "transform": [model.step, 0, 0, 0, -model.step, cfg.size_m],
        "coordinates": "local east, north and height above mean sea level in metres, row zero north",
        "layers": {},
    }
    for key, v in a.items():
        record = raster(v, folder, key)
        if key.endswith("_z"):
            record.update(unit="m", valid_mask=key[:-2])
        if key in ("receiver", "watershed", "catchment"):
            record["authoritative"] = "layers.npz"
        meta["layers"][key] = record
    np.savez_compressed(path / "layers.npz", **a)
    graph = model.graph
    keys = list(graph)
    matrix = nx.to_scipy_sparse_array(
        graph, nodelist=keys, weight="minutes", format="csr"
    )
    sparse.save_npz(path / "travel_minutes.npz", matrix)
    record = {
        "order": keys,
        "nodes": dict(graph.nodes(data=True)),
        "edges": [
            dict(start=u, end=v, **attrs) for u, v, attrs in graph.edges(data=True)
        ],
    }
    for name, data in [("graph", record), ("metadata", meta), ("stats", model.stats)]:
        (path / (name + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False)
        )
    with (path / "infrastructure.geojson").open("w") as f:
        json.dump(
            {"type": "FeatureCollection", "features": list(vectors(model))},
            f,
            separators=(",", ":"),
            allow_nan=False,
        )
    with (path / "profiles.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "section",
                "mode",
                "chainage_m",
                "east_m",
                "north_m",
                "terrain_before_corridor_m",
                "alignment_m",
                "grade_pct",
                "structure",
            ]
        )
        for i, r in enumerate(model.sections):
            grades = np.gradient(r["height"], r["length"])
            for s, (x, y), base, h, slope, code in zip(
                r["length"],
                r["points"],
                r["ground"],
                r["height"],
                grades,
                r["structure"],
            ):
                writer.writerow(
                    [
                        i,
                        r["mode"],
                        *[round(v, 4) for v in (s, x, y, base, h, slope * 100)],
                        STRUCTURES[code],
                    ]
                )
