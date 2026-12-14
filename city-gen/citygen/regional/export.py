"""Local metric products. All geometries are east/north in Stage 1 metres."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import save_npz
from shapely import LineString, Point, box, union_all
from shapely.geometry import mapping

from citygen.geography.export import UNITS

from .land import USES, blocks
from .movement import SCENARIOS

CLASSES = {
    "use": ["open", *USES[:6]],
    "constraint": [
        "preferred",
        "adaptable",
        "restricted",
        "reserved",
        "protected",
        "water",
    ],
    "strategy": [
        "open",
        "natural",
        "graded",
        "terraced",
        "elevated",
        "underground",
        "span",
    ],
}


def polygons(mask):
    # Coalesce horizontal runs, retaining the exact planning-cell perimeter.
    runs = []
    n = len(mask)
    for y, row in enumerate(mask):
        for start, end in np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(
            -1, 2
        ):
            runs.append(box(start * 24, (n - 1 - y) * 24, end * 24, (n - y) * 24))
    if runs:
        yield union_all(runs).simplify(0)


def vectors(plan):
    def feature(shape, category, **attrs):
        return {
            "type": "Feature",
            "properties": {"feature": category, **attrs},
            "geometry": mapping(shape),
        }

    a = plan.layers
    n = len(a["urban"]) // 2
    for r in plan.nodes:
        yield feature(
            Point(r["x"], r["y"]), "center" if r["id"] < plan.k else "gateway", **r
        )
    seen = set()
    for r in plan.routes:
        pts = [(i % n * 48 + 24, (n - i // n) * 48 - 24) for i in r["cells"]]
        yield feature(
            LineString(pts), "service", **{k: v for k, v in r.items() if k != "cells"}
        )
        for j in r["crossings"]:
            pair = tuple(sorted(r["cells"][j : j + 2]))
            if pair not in seen:
                yield feature(LineString(pts[j : j + 2]), "span", bank_ids=pair)
                seen.add(pair)
    for lane in plan.approaches:
        yield feature(
            LineString(
                [(i % n * 48 + 24, (n - i // n) * 48 - 24) for i in lane["cells"]]
            ),
            "marine_approach",
            **lane,
        )
    for p in plan.canals:
        yield feature(
            LineString([(x * 24 + 12, (2 * n - y) * 24 - 12) for y, x in p]), "canal"
        )
    for label in range(1, plan.stats["agglomerations"] + 1):
        for poly in polygons(a["agglomeration"] == label):
            yield feature(poly, "agglomeration", id=label)
    for key in (
        "park",
        "greenway",
        "ventilation_corridor",
        "retention",
        "protected",
        "terrace",
    ):
        for poly in polygons(a[key]):
            yield feature(poly, key)


def raster(v, path, key):
    unit = UNITS.get(key, "relative")
    if key in ("grade_target", "fill", "cut"):
        unit = "m"
    if key in ("population", "employment", "night", "day"):
        unit = "activity per planning cell"
    if key in SCENARIOS or key == "load":
        unit = "fraction of trips"
    if key == "axis":
        unit = "degrees counterclockwise from east, modulo 180"
    if key in CLASSES or key in ("agglomeration", "settlement"):
        unit = "class or group ID"
    if v.dtype.kind == "b":
        image = Image.fromarray(v)
        unit = "mask"
        offset = 0
        scale = 1
    elif v.dtype.kind in "iu" and v.max() <= 65535:
        image = Image.fromarray(v.astype("B" if v.max() < 256 else "uint16"))
        offset = 0
        scale = 1
    else:
        offset = float(v.min())
        scale = (float(v.max()) - offset) / 65535 or 1
        image = Image.fromarray(
            np.clip(np.rint((v - offset) / scale), 0, 65535).astype("uint16")
        )
    image.save(path / (key + ".png"), compress_level=2)
    return {
        "dtype": str(v.dtype),
        "unit": unit,
        "png_offset": offset,
        "png_scale": scale,
    }


def export(plan, path):
    path = Path(path)
    folder = path / "layers"
    folder.mkdir(parents=True, exist_ok=True)
    a = plan.layers
    size = plan.geography.config.size_m
    meta = {
        "version": 1,
        "config": asdict(plan.config),
        "geography": asdict(plan.geography.config),
        "coordinates": "local metres east/north, northwest first, pixel centers",
        "transform": [24, 0, 0, 0, -24, size],
        "detail_origin_sw_m": plan.origin,
        "classes": CLASSES,
        "scenarios": SCENARIOS,
        "layers": {},
    }
    for key, v in a.items():
        meta["layers"][key] = raster(v, folder, key)
    np.savez_compressed(path / "layers.npz", **a)
    np.savez_compressed(
        path / "demand.npz",
        od=plan.od,
        minutes=plan.times,
        **{
            key: blocks(a[key], 8).sum((1, 3))
            for key in ("population", "employment", "leisure", "freight")
        },
    )
    save_npz(path / "terrain_48m.npz", plan.terrain_graph)
    save_npz(path / "services.npz", plan.graph)
    for name, record in [
        ("metadata", meta),
        (
            "network",
            {"nodes": plan.nodes, "routes": plan.routes, "approaches": plan.approaches},
        ),
        ("stats", plan.stats),
    ]:
        (path / (name + ".json")).write_text(json.dumps(record, indent=2))
    (path / "plan.geojson").write_text(
        json.dumps(
            {"type": "FeatureCollection", "features": list(vectors(plan))},
            separators=(",", ":"),
        )
    )
    detail = path / "detail"
    detail.mkdir(exist_ok=True)
    detail_meta = {
        "origin_sw_m": plan.origin,
        "resolution_m": 1.5,
        "size_m": size / 4,
        "layers": {},
    }
    for key in (
        "urban",
        "intensity",
        "strategy",
        "use",
        "vertical",
        "load",
        "greenway",
        "protected",
        "bridge",
        "axis",
    ):
        detail_meta["layers"][key] = raster(plan.sample(key), detail, key)
    (detail / "metadata.json").write_text(json.dumps(detail_meta, indent=2))
