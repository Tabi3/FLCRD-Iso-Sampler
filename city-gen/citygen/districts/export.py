"""Exact terrace polygons, vertical breaklines and multimodal graph."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import shapely as sh
from scipy.sparse import save_npz
from shapely.geometry import mapping

from citygen.regional.export import raster

from .mesh import TYPES


def features(model):
    def feature(k, geom, **attrs):
        return {
            "type": "Feature",
            "properties": dict(feature=k, **attrs),
            "geometry": mapping(geom),
        }

    for anchor in model.anchors:
        yield feature(
            "anchor",
            sh.Point(anchor["xy"]),
            district=anchor["district"],
            kind=anchor["kind"],
        )
    for group, records in [("district", model.districts), ("cell", model.cells)]:
        for i, r in enumerate(records):
            attrs = {k: v for k, v in r.items() if k != "geometry"}
            attrs.setdefault("id", i)
            yield feature(group, r["geometry"], **attrs)
    if not model.terraces:
        for plot in model.plots:
            yield feature("plot", model.polygons[plot["id"]], **plot)
    heights = {r["id"]: r["height_m"] for r in model.terraces}
    for r in model.terraces:
        neighbors = r["adjacent"]
        yield feature(
            "terrace",
            model.polygons[r["id"]],
            **r,
            upper=[i for i in neighbors if heights[i] > r["height_m"]],
            lower=[i for i in neighbors if heights[i] < r["height_m"]],
        )
    for r in model.junctions:
        yield feature("junction", sh.Point(r["xyz"]), **r)
    for r in model.roads:
        points = np.column_stack([r["points"], r["height"]])
        yield feature(
            "street",
            sh.LineString(points),
            **{
                k: v
                for k, v in r.items()
                if k not in ("points", "height", "structure", "ground")
            },
        )
    for r in model.links:
        pts = np.column_stack([r["points"], r["height"]])
        geom = sh.LineString(pts)
        if geom.length == 0:
            geom = sh.Point(pts[0])
        yield feature(
            "connection",
            geom,
            start=r["start"],
            end=r["end"],
            kind=r["kind"],
            access_gain=r.get("access_gain"),
            from_z=float(pts[0, 2]),
            to_z=float(pts[-1, 2]),
        )
    # Merge adjacent 6 m runs by ordered high / low terrace IDs.
    groups = {}
    z = model.layers["terraced"]
    for y, x, axis, ids in model.boundaries:
        h1 = z[y, x]
        h2 = z[y + 1 - axis, x + axis]
        start = np.column_stack([(x + axis) * 6, (len(z) - y - 1 + axis) * 6])
        stops = start + np.array([(1 - axis) * 6, -axis * 6])
        lines = sh.linestrings(np.stack([start, stops], axis=1))
        for pair, segment, dz in zip(ids, lines, h1 - h2):
            key = tuple(map(int, pair if dz > 0 else pair[::-1]))
            groups.setdefault(key, []).append((segment, abs(float(dz))))
    for (upper, lower), items in groups.items():
        geom = sh.line_merge(sh.MultiLineString([v[0] for v in items]))
        yield feature(
            "retaining_edge",
            geom,
            upper=upper,
            lower=lower,
            max_height_m=max(t[1] for t in items),
        )


def export(model, path, *, include_npz=True):
    root = Path(path)
    folder = root / "layers"
    folder.mkdir(parents=True, exist_ok=True)
    m = model.infrastructure
    meta = {
        "version": 2,
        "plot_reference": "plot_id matches terrace ID when graded. cell_id and street_id are GeoJSON IDs plus one.",
        "config": asdict(model.config),
        "source": asdict(m.plan.geography.config),
        "coordinates": "local east/north and height in metres, north up, sample centers",
        "transform": [6, 0, 0, 0, -6, m.plan.geography.config.size_m],
        "district_types": TYPES,
        "natural_forms": [
            "water",
            "bench",
            "slope",
            "ridge",
            "valley",
            "cliff",
            "pass",
        ],
        "layers": {},
    }
    a = model.layers
    for k, v in a.items():
        rec = raster(v, folder, k)
        if k in ("infrastructure", "regional_target", "terraced", "street_z"):
            rec["unit"] = "m"
        if k in ("field_axis", "natural_slope", "contour_axis", "orientation"):
            rec["unit"] = "degrees"
        if k == "tread":
            rec["unit"] = "0 ungraded, 1 lower, 2 middle, 3 upper within grading_group"
        if k == "station_minutes":
            rec["unit"] = "minutes, -1 unreachable or outside bench"
        if k in (
            "grading_group",
            "cell_id",
            "plot_id",
            "division",
            "terrace_id",
            "district",
            "street_id",
        ):
            rec["unit"] = "ID, 0 outside"
        meta["layers"][k] = rec
    if include_npz:
        np.savez_compressed(root / "layers.npz", **a)
    if model.search:
        (root / "search.json").write_text(json.dumps(model.search, allow_nan=False))
    save_npz(root / "minutes.npz", model.cost)
    graph = {
        "order": list(model.ids),
        "nodes": dict(model.graph.nodes(data=True)),
        "edges": [dict(u=u, v=v, **e) for u, v, e in model.graph.edges(data=True)],
    }
    for key, data in [("metadata", meta), ("graph", graph), ("stats", model.stats)]:
        (root / (key + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False))
    with (root / "districts.geojson").open("w") as f:
        f.write('{"type":"FeatureCollection","features":[')
        for i, feat in enumerate(features(model)):
            if i:
                f.write(",")
            json.dump(feat, f, allow_nan=False, separators=(",", ":"))
        f.write("]}")
    detail = root / "detail"
    detail.mkdir(exist_ok=True)
    info = {
        "origin_sw_m": m.plan.origin,
        "size_m": m.plan.geography.config.size_m / 4,
        "resolution_m": 1.5,
        "layers": {},
    }
    for key in (
        "terraced",
        "tread",
        "riser",
        "elevation",
        "terrace_id",
        "grading_group",
        "cell_id",
        "plot_id",
        "near_square",
        "square_cell",
        "rectangular_plot",
        "retaining",
        "canal",
        "canal_bridge",
        "canal_tunnel",
        "road",
        "street_z",
        "district",
        "cut",
        "fill",
        "station_minutes",
    ):
        info["layers"][key] = raster(model.window(key), detail, key)
    (detail / "metadata.json").write_text(json.dumps(info, indent=2))
