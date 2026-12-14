import json
import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.sparse import load_npz
from shapely.geometry import shape

from citygen.geography import Geography, GeographyConfig
from citygen.regional import RegionalConfig, RegionalPlan, load_region
from citygen.regional.network import lattice


class RegionalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = Geography.generate(GeographyConfig(resolution_m=24))
        cls.p = RegionalPlan.generate(cls.g)

    def test_masks_and_reachability(self):
        p = self.p
        a = p.layers
        for key in (
            "water",
            "protected",
            "greenway",
            "park",
            "ventilation_corridor",
            "wetland",
            "retention",
            "canal",
        ):
            self.assertFalse(np.any(a[key] & a["urban"]), key)
        seeds = np.zeros_like(a["urban"])
        for r in p.nodes[: p.k]:
            seeds[r["y"] // -24 % len(seeds), r["x"] // 24] = True
        np.testing.assert_array_equal(
            nd.binary_propagation(seeds, mask=a["urban"]), a["urban"]
        )
        self.assertFalse((a["bridge"] & a["protected"]).any())
        np.testing.assert_array_equal(
            a["grade_target"][~a["urban"]], a["elevation"][~a["urban"]]
        )
        self.assertFalse(np.any(a["axis"] % 15))
        self.assertEqual(p.stats["crossings"], len(p.stats["network"]["span_closures"]))

    def test_demand_and_queries(self):
        p = self.p
        np.testing.assert_allclose(p.od.sum((1, 2)), 1)
        with self.assertRaises(IndexError):
            p.path(-1, 0)
        reference = nx.from_scipy_sparse_array(p.graph)
        for i in range(1, len(p.nodes)):
            t, path = p.path(i, 0)
            self.assertAlmostEqual(t, nx.dijkstra_path_length(reference, i, 0))
            self.assertAlmostEqual(t, nx.path_weight(reference, path, "weight"))
        self.assertLessEqual(len(p.stats["iterations"]), 5)
        self.assertAlmostEqual(p.layers["population"].sum(dtype="d"), 1.0, places=6)
        self.assertTrue(all(x["seconds"] > 0 for x in p.stats["iterations"]))

    def test_config_and_sensitivity(self):
        with self.assertRaises(ValueError):
            RegionalConfig(urban_coverage=1.2)
        old = self.g.layers["elevation"].copy()
        plan = RegionalPlan.generate(
            self.g,
            RegionalConfig(
                urban_coverage=0.3,
                verticality=0,
                terraform_intensity=0,
                population=100000,
                canal_preference=0,
            ),
        )
        self.assertAlmostEqual(
            plan.layers["population"].sum(dtype="d"), 100000, places=1
        )
        for key in ("vertical", "cut", "fill", "canal"):
            self.assertFalse(plan.layers[key].any())
        np.testing.assert_array_equal(self.g.layers["elevation"], old)
        self.assertFalse(self.g.layers["elevation"].flags.writeable)

    def test_river_and_barrier(self):
        a = {
            k: np.zeros((32, 32), bool)
            for k in (
                "river",
                "ocean",
                "protected",
                "margin",
                "canal",
                "lake",
                "greenway",
            )
        }
        for k in ("flood", "elevation", "slope"):
            a[k] = np.zeros((32, 32), "f")
        a["eligible"] = np.ones((32, 32), bool)
        a["river"][:, 14:16] = True
        a["eligible"][:, 14:16] = False
        G, main, _ = lattice(a)
        self.assertGreater(G[6, 8], 0)
        self.assertTrue(main[0, 0] and main[0, -1])
        a["protected"][:, 14:16] = True
        G, main, _ = lattice(a)
        self.assertEqual(G[6, 8], 0)
        self.assertFalse(main[0, 0] and main[0, -1])

    def test_overlap(self):
        for name in ("urban", "population", "axis", "agglomeration"):
            left = self.p.sample(name, 0, 0, 768)
            right = self.p.sample(name, 384, 0, 768)
            np.testing.assert_array_equal(left[:, 256:], right[:, :256])
        with self.assertRaises(ValueError):
            self.p.sample("urban", -1, 0)

    def test_reload_export(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.g.export(root / "geo")
            plan = RegionalPlan.generate(load_region(root / "geo"))
            for key, v in self.p.layers.items():
                np.testing.assert_array_equal(plan.layers[key], v, err_msg=key)
            plan.export(root)
            self.assertEqual((load_npz(root / "services.npz") != plan.graph).nnz, 0)
            data = json.loads((root / "plan.geojson").read_text())
            polys = [
                shape(f["geometry"])
                for f in data["features"]
                if f["properties"]["feature"] == "agglomeration"
            ]
            self.assertAlmostEqual(
                sum(v.area for v in polys), plan.layers["urban"].sum() * 576
            )
            self.assertTrue(all(p.is_valid for p in polys))
            info = json.loads((root / "metadata.json").read_text())
            for k, rec in info["layers"].items():
                with Image.open(root / "layers" / (k + ".png")) as im:
                    recovered = (
                        np.asarray(im, dtype=float) * rec["png_scale"]
                        + rec["png_offset"]
                    )
                    np.testing.assert_allclose(
                        recovered, plan.layers[k], atol=rec["png_scale"] * 0.52 + 1e-5
                    )
