"""Compiled linear array sweeps keep the four-million-node graph compact."""

import ctypes as ct
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage as nd


@lru_cache(maxsize=1)
def kernel():
    with TemporaryDirectory() as td:
        so = str(Path(td) / "flow.so")
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("drainage.cpp")),
                "-o",
                so,
            ],
            check=True,
        )
        lib = ct.CDLL(so)
    lib.flood.argtypes = [ct.c_int] + [ct.c_void_p] * 8
    lib.accumulate.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 5
    lib.accumulate.restype = None
    return lib


def route(z, sea):
    n = len(z)
    assert (
        z.shape == sea.shape == (n, n) and z.dtype == np.float32 and sea.dtype == bool
    )
    z, sea = map(np.ascontiguousarray, (z, sea))
    arrays = [np.zeros(z.shape, t) for t in ("f", "i", "i", "i", "B", "i")]
    if kernel().flood(n, *(a.ctypes.data for a in (z, sea, *arrays))) != z.size:
        raise ValueError("Incomplete drainage or receiver cycle")
    return arrays


def drain(z, sea, rain, step, threshold):
    level, to, area, basin, order, seq = route(z, sea)
    runoff = np.ascontiguousarray(np.where(sea, 0, rain * step**2 / 1000), dtype="f")
    kernel().accumulate(
        z.size,
        max(1, round(threshold / step**2)),
        *(a.ctypes.data for a in (seq, to, area, order, runoff)),
    )
    del seq
    depth = np.maximum(0, level - z)
    labels, _num = nd.label((depth > 0.30) & ~sea)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    lake = counts[labels] * step**2 >= 15000
    stream = (order > 0) & ~sea
    width = np.where(
        stream, np.clip(6 * (area * (step**2 / 1e6)) ** 0.74, 2, 180), 0
    ).astype("f")
    dist, idx = nd.distance_transform_edt(~stream, return_indices=True)
    nearest = width[tuple(idx)]
    river = (dist * step <= nearest / 2) & ~sea & ~lake
    bank_depth = np.clip(nearest * 0.09, 0.4, 8) * np.maximum(
        0, 1 - (dist * step / np.maximum(1, nearest * 0.5)) ** 2
    )
    depth = np.where(
        sea, -z, np.where(lake, depth, np.where(river, bank_depth, 0))
    ).astype("f")
    return {
        "conditioned": level,
        "receiver": to,
        "catchment": area,
        "watershed": basin,
        "stream_order": order,
        "runoff": runoff,
        "lake": lake,
        "river": river,
        "width": width,
        "water_depth": depth,
    }


def reaches(a, n, step):
    """Regional centerlines split at confluences. Include the receiving node."""
    nodes = np.flatnonzero(a["width"])
    to = a["receiver"].ravel()
    counts = np.bincount(to[nodes], minlength=n * n)
    for start in nodes[counts[nodes] != 1]:
        chain = [int(start)]
        p = to[start]
        while p >= 0:
            chain.append(int(p))
            if counts[p] != 1 or to[p] < 0:
                break
            p = to[p]
        q = np.asarray(chain)
        points = np.column_stack(((q % n + 0.5) * step, (n - q // n - 0.5) * step))
        yield chain, points


def detail_streams(a, out, c, x, y, child):
    from PIL import Image, ImageDraw

    size = child.n
    r = child.resolution_m
    mask = Image.new("F", (size, size))
    draw = ImageDraw.Draw(mask)
    for chain, points in reaches(a, c.n, c.resolution_m):
        if np.any(points.max(axis=0) < [x - 100, y - 100]) or np.any(
            points.min(axis=0) > [x + child.size_m + 100, y + child.size_m + 100]
        ):
            continue
        # Integer line coordinates relative to the same global pixel lattice.
        px = np.floor((points[:, 0] - x) / r)
        py = np.floor((y + child.size_m - points[:, 1]) / r)
        for k, p in enumerate(chain[:-1]):
            width = float(a["width"].flat[p])
            diameter = max(1, round(width / r))
            draw.line((px[k], py[k], px[k + 1], py[k + 1]), fill=width, width=diameter)
            # Round caps close gaps on the outer bank of each D8 bend.
            radius = diameter // 2
            if radius:
                for j in (k, k + 1):
                    draw.ellipse(
                        (
                            px[j] - radius,
                            py[j] - radius,
                            px[j] + radius,
                            py[j] + radius,
                        ),
                        fill=width,
                    )
    w = np.asarray(mask)
    river = (w > 0) & ~out["ocean"] & ~out["lake"]
    out["water_depth"][out["river"]] = 0
    out["water_depth"][river] = np.clip(0.09 * w[river], 0.4, 8)
    out["river"] = river
    out["estuary"] &= river
