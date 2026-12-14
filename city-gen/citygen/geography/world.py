import time
from dataclasses import replace

import numpy as np
from scipy import ndimage as nd

from .analysis import physical
from .config import GeographyConfig
from .graphs import Grid, graph_layers
from .validation import validate


class Geography:
    def __init__(self, config, layers, stats, origin=(0, 0)):
        self.config = config
        self.layers = layers
        self.stats = stats
        self.origin = origin
        self._graphs = {}

    @classmethod
    def generate(cls, config=None):
        c = config or GeographyConfig()
        t = time.perf_counter()
        a, stats = physical(c)
        stats.update(validate(a, c))
        world = cls(c, a, stats)
        stats["physical_s"] = time.perf_counter() - t
        start = time.perf_counter()
        ground = world.graph()
        world.graph("marine")
        stats["graph_build_s"] = time.perf_counter() - start
        graph_layers(a, c, ground)
        stats["region_s"] = time.perf_counter() - t
        world.freeze()
        return world

    def freeze(self):
        for layer in self.layers.values():
            layer.flags.writeable = False

    def graph(self, mode="land"):
        if mode == "drainage":
            return self.layers["receiver"]
        if mode not in ("land", "marine"):
            raise ValueError(mode)
        if mode not in self._graphs:
            self._graphs[mode] = Grid(self.layers, self.config, marine=mode == "marine")
        return self._graphs[mode]

    def default_window(self):
        c = self.config
        a = self.layers
        # Maximize accessible shore, drainage and relief in a quarter-width window.
        n = c.n
        step = max(1, n // 256)
        h = a["harbor"][::step, ::step]
        size = len(h) // 4
        near = np.exp(-nd.distance_transform_edt(~h) / size)
        slope = a["slope"][::step, ::step]
        eligible = (~a["ocean"][::step, ::step]) & (slope < 18)
        score = near * (
            eligible
            + 0.25 * np.minimum(1, slope / 20)
            + 2 * a["river"][::step, ::step]
            + 0.45 * a["accessibility"][::step, ::step]
        )
        score = nd.uniform_filter(score, size)
        shore_share = nd.uniform_filter(h.astype("f"), size)
        score *= np.where((shore_share > 0.07) & (shore_share < 0.28), 3.0, 1.0)
        mouths = a["catchment"] * a["harbor"]
        if mouths.max() > 0:
            iy, ix = np.unravel_index(mouths.argmax(), mouths.shape)
            yy, xx = np.ogrid[: len(h), : len(h)]
            score *= 1 + np.exp(
                -((yy - iy / step) ** 2 + (xx - ix / step) ** 2) / (0.5 * size) ** 2
            )
        b = size // 2
        row, col = np.unravel_index(score[b:-b, b:-b].argmax(), score[b:-b, b:-b].shape)
        return int(col * step * c.resolution_m), int(
            0.75 * c.size_m - row * step * c.resolution_m
        )

    def window(self, x=None, y=None, size_m=3072, resolution_m=1.5):
        """World-aligned sample of regional layers. Routing IDs stay regional."""
        t = time.perf_counter()
        c = self.config
        if "parent_size_m" in self.stats:
            raise ValueError("Request windows from the parent region")
        if x is None and y is None:
            x, y = self.default_window()
        if x is None or y is None or min(x, y) < 0 or max(x, y) + size_m > c.size_m:
            raise ValueError("Detail window outside region")
        child = replace(c, size_m=size_m, resolution_m=resolution_m)
        u = (np.arange(child.n) + 0.5) * resolution_m
        xx = x + u
        yy = y + u[::-1]
        cols = xx / c.resolution_m - 0.5
        rows = (c.size_m - yy) / c.resolution_m - 0.5
        ij = np.ix_(
            np.clip(np.floor(rows + 0.5).astype(int), 0, c.n - 1),
            np.clip(np.floor(cols + 0.5).astype(int), 0, c.n - 1),
        )
        coords = np.array(np.broadcast_arrays(rows[:, None], cols))
        continuous = {
            "elevation",
            "original",
            "solar",
            "rainfall",
            "moisture",
            "cooling",
            "wet_speed",
            "dry_speed",
            "relief",
            "ventilation",
            "bathymetry",
        }
        out = {}
        for key, field in self.layers.items():
            if key in continuous:
                out[key] = nd.map_coordinates(field, coords, order=1, mode="nearest")
            else:
                out[key] = field[ij]
        del coords
        # Absolute coordinates and a regional falloff avoid tile-dependent seams.
        phase = np.random.default_rng([c.seed, 509]).uniform(0, 6.28, 3)
        fine = np.zeros((child.n, child.n), "f")
        for i, k in enumerate((0.13, 0.41, 0.83)):
            fine += np.outer(
                np.sin(yy * k + phase[i]), np.cos(xx * k * 0.85 + phase[i])
            ) * (0.21 / (i + 1))
        permitted = ~(out["ocean"] | out["lake"] | out["river"] | out["preserve"])
        out["elevation"] += fine * permitted * np.clip(out["elevation"] / 12, 0, 1)
        # Retain wet/dry classification near the interpolated coast.
        sea = out["ocean"]
        out["elevation"][sea] = np.minimum(out["elevation"][sea], -0.01)
        out["elevation"][~sea] = np.maximum(out["elevation"][~sea], 0)
        out["bathymetry"] = np.maximum(0, -out["elevation"])
        out["water_depth"][sea] = out["bathymetry"][sea]
        from .hydrology import detail_streams

        detail_streams(self.layers, out, c, x, y, child)
        out["parent_node"] = (ij[0] * c.n + ij[1]).astype("i")
        stats = {
            "window_s": time.perf_counter() - t,
            "parent_size_m": c.size_m,
            "parent_resolution_m": c.resolution_m,
            "parent_n": c.n,
        }
        result = Geography(child, out, stats, (float(x), float(y)))
        from .hydrology import reaches

        result.detail_reaches = [
            (ids, p)
            for ids, p in reaches(self.layers, c.n, c.resolution_m)
            if np.all(p.max(axis=0) >= [x, y])
            and np.all(p.min(axis=0) <= [x + size_m, y + size_m])
        ]
        result.freeze()
        return result

    def export(self, path):
        from .export import export

        export(self, path)
