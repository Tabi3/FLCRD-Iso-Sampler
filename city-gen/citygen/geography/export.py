"""Metric arrays, north-up previews and local-coordinate vector features."""

import itertools
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import contourpy
import numpy as np
from PIL import Image
from shapely import LineString, Polygon, box
from shapely.geometry import mapping

from .hydrology import reaches

UNITS = {
    "original": "m",
    "elevation": "m",
    "conditioned": "m",
    "bathymetry": "m",
    "relief": "m",
    "water_depth": "m",
    "width": "m",
    "slope": "deg",
    "aspect": "deg clockwise from north",
    "curvature": "1/m",
    "wind_axis": "deg counterclockwise from east, modulo 180",
    "rainfall": "mm/year",
    "runoff": "m3/year",
    "catchment": "regional pixels",
    "receiver": "regional flat index, -1 marine",
    "parent_node": "regional flat index",
    "watershed": "outlet index + 1",
    "traversal_cost": "equivalent metres",
    "redundancy": "neighbor count",
    "connectivity": "component ID",
    "stream_order": "Strahler order",
    "vegetation": "class ID",
    "landform": "class ID",
    "bottlenecks": "mean unit current",
}
for season in ("wet", "dry"):
    for k in ("east", "north", "speed"):
        UNITS[season + "_" + k] = "m/s"
CLASSES = {
    "vegetation": [
        "water",
        "coastal",
        "mangrove",
        "wetland",
        "riparian",
        "lowland forest",
        "highland forest",
        "grassland",
        "rock",
    ],
    "landform": [
        "ocean",
        "lowland",
        "valley",
        "floodplain",
        "plateau",
        "ridge",
        "escarpment",
        "pass",
        "lake",
        "harbor",
        "headland",
        "cliff",
        "foothills",
    ],
}


def vectors(g):
    a = g.layers
    c = g.config
    x, y = g.origin
    n = c.n
    r = c.resolution_m
    frame = box(x, y, x + c.size_m, y + c.size_m)

    def feature(geom, kind, **kwargs):
        return {
            "type": "Feature",
            "properties": dict(kind=kind, **kwargs),
            "geometry": mapping(geom),
        }

    u = np.arange(-1, n + 1) * r + r / 2
    for k in (
        "ocean",
        "harbor",
        "entrance",
        "island",
        "lake",
        "preserve",
        "wetland",
        "navigable",
    ):
        rings, offsets = contourpy.contour_generator(
            x=x + u, y=y + u, z=np.pad(a[k][::-1], 1), fill_type="OuterOffset"
        ).filled(0.5, 2)
        for pts, idx in zip(rings, offsets):
            p = Polygon(pts[: idx[1]], [pts[i:j] for i, j in itertools.pairwise(idx)])
            if p.area < r * r * 6:
                continue
            if not p.is_valid:
                p = p.buffer(0)
            yield feature(p.simplify(r * 0.6), k)
    if "parent_node" not in a:
        for chain, points in reaches(a, n, r):
            yield feature(
                LineString(points).simplify(r * 0.4),
                "stream",
                order=int(a["stream_order"].flat[chain[0]]),
                width_m=float(a["width"].flat[chain[-2]]),
                start=chain[0],
                end=chain[-1],
            )
    else:
        for chain, points in g.detail_reaches:
            segment = LineString(points).intersection(frame)
            if segment.length > 0:
                yield feature(segment, "stream", start=chain[0], end=chain[-1])


def export(g, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    c = g.config
    x, y = g.origin
    meta = {
        "version": 1,
        "config": asdict(c),
        "origin_sw_m": [x, y],
        "shape": [c.n, c.n],
        "transform": [c.resolution_m, 0, x, 0, -c.resolution_m, y + c.size_m],
        "coordinates": "local east/north metres, pixel centers, north-up, mean sea level zero",
        "classes": CLASSES,
        "stats": g.stats,
        "layers": {},
    }
    with zipfile.ZipFile(
        path / "layers.npz", "w", zipfile.ZIP_DEFLATED, compresslevel=1
    ) as z:
        for k, v in sorted(g.layers.items()):
            with z.open(k + ".npy", "w") as f:
                np.lib.format.write_array(f, v, allow_pickle=False)
            record = {
                "dtype": str(v.dtype),
                "unit": UNITS.get(k, "mask" if v.dtype == bool else "relative"),
            }
            if v.dtype == bool:
                pil = Image.fromarray(v)
                record["png_scale"] = 1 / 255
            elif v.dtype == np.uint8:
                pil = Image.fromarray(v)
                record["png_scale"] = 1
            elif v.dtype.kind == "i":
                # Lossless IDs in NPZ. RGB preserves 24-bit IDs at default size.
                rgb = np.stack([(v >> i) & 255 for i in (16, 8, 0)], axis=-1).astype(
                    "B"
                )
                pil = Image.fromarray(rgb)
                record["png_encoding"] = (
                    "RGB big-endian low 24 bits; authoritative IDs in NPZ"
                )
            else:
                low, high = float(v.min()), float(v.max())
                scale = (high - low) / 65535 if high > low else 1
                pil = Image.fromarray(
                    np.clip(np.rint((v - low) / scale), 0, 65535).astype("uint16")
                )
                record.update(png_scale=scale, png_offset=low)
            pil.save(path / (k + ".png"), compress_level=2)
            meta["layers"][k] = record
    (path / "metadata.json").write_text(json.dumps(meta, indent=2))
    with (path / "geography.geojson").open("w") as f:
        f.write('{"type":"FeatureCollection","features":[')
        for i, item in enumerate(vectors(g)):
            if i:
                f.write(",")
            json.dump(item, f, separators=(",", ":"))
        f.write("]}")
    if "parent_node" not in g.layers:
        export_graphs(g, path)


def export_graphs(g, path):
    """Store graph costs and node masks without Python object serialization."""
    from scipy.sparse import save_npz

    info = {}
    for mode in ("land", "marine"):
        graph = g.graph(mode)
        save_npz(path / f"{mode}_graph.npz", graph.cost)
        np.save(path / f"{mode}_valid.npy", graph.valid)
        info[mode] = {
            "step_m": graph.step,
            "shape": graph.shape,
            "node_ids": "row-major from northwest, block centers",
            "cost": "equivalent metres, symmetric CSR",
        }
    (path / "graphs.json").write_text(json.dumps(info, indent=2))
