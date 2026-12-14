"""Stage 3 integration tests. The test region is generated once per suite."""

import os
import unittest

import networkx as nx
import numpy as np
from shapely.geometry import shape

from citygen.geography import Geography
from citygen.infrastructure import Infrastructure, InfrastructureConfig, load_plan
from citygen.infrastructure.export import vectors
from citygen.infrastructure.layout import DESIGNS
from citygen.regional import RegionalPlan


class InfrastructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if "STAGE1" in os.environ:
            plan = load_plan(os.environ["STAGE1"], os.environ["STAGE2"])
        else:
            plan = RegionalPlan.generate(Geography.generate())
        cls.m = Infrastructure.generate(plan)

    def test_topology(self):
        m = self.m
        self.assertTrue(nx.is_connected(m.graph))
        for i in range(1, len(m.plan.nodes)):
            cost, nodes = m.path(0, i)
            self.assertAlmostEqual(cost, nx.path_weight(m.graph, nodes, "minutes"))
        rail = m.graph.subgraph(
            [k for k, attr in m.graph.nodes(data=True) if attr["mode"] == "rail"]
        )
        self.assertTrue(nx.is_connected(rail))
        self.assertEqual(
            set(range(len(m.plan.routes))),
            {j for r in m.sections for j in r["services"] if j >= 0},
        )

    def test_continuity(self):
        endpoints = {}
        for r in self.m.sections:
            design = next(d for d in DESIGNS if r["mode"] == d.mode)
            distances = np.diff(r["length"])
            self.assertTrue((distances > 0).all())
            self.assertLessEqual(
                np.max(abs(np.diff(r["height"]) / distances)), design.grade + 1e-6
            )
            for key, j in (("start", 0), ("end", -1)):
                pos = [*r["points"][j], r["height"][j]]
                np.testing.assert_allclose(
                    endpoints.setdefault((r["mode"], r[key]), pos), pos, atol=1e-6
                )
        self.assertGreaterEqual(self.m.stats["minimum_modal_gap_m"], 8)

    def test_terrain(self):
        source = self.m.plan.geography.layers
        a = self.m.layers
        mask = source["preserve"] | source["ocean"] | source["wetland"]
        np.testing.assert_array_equal(a["elevation"][mask], source["elevation"][mask])
        np.testing.assert_allclose(
            a["fill"] - a["cut"], a["elevation"] - source["elevation"]
        )
        self.assertEqual(
            a["catchment"][source["ocean"]].sum(), (~source["ocean"]).sum()
        )
        self.assertFalse(
            (a["supports"] & (source["river"] | source["lake"] | a["canal"])).any()
        )
        for channel in self.m.channels:
            if channel["built"]:
                from citygen.infrastructure.layout import index

                ij = index(channel["points"][[0, -1]], len(mask), self.m.step)
                self.assertTrue((source["river"] | source["lake"])[ij].all())

    def test_culvert_inverts(self):
        lines = set()
        for c in self.m.conduits:
            p = c["points"]
            self.assertTrue((np.diff(p[:, 2]) < 0).all())
            self.assertNotIn(p.tobytes(), lines)
            lines.add(p.tobytes())
        self.assertLessEqual(len(lines), self.m.stats["culvert_sites"])

    def test_vector_validity(self):
        for f in vectors(self.m):
            geom = shape(f["geometry"])
            self.assertTrue(geom.is_valid, f["properties"])
            if f["properties"]["kind"] == "alignment":
                self.assertTrue(geom.has_z and geom.is_simple)

    def test_invalid_config(self):
        for opts in ({"grading": -1}, {"pier_spacing": 0}, {"canal_width": np.inf}):
            with self.assertRaises(ValueError):
                InfrastructureConfig(**opts)

    def test_canal_envelope(self):
        from citygen.infrastructure.canals import CanalEnvelope

        canal = np.zeros((10, 10), bool)
        canal[5, 5] = True
        p = np.array([[21.0, 24.0], [21.0, 30.0]])
        bounds = CanalEnvelope(canal, np.full(canal.shape, 40.0), 6, 2.5)
        mask, high, low = bounds.bounds(p, 28)
        self.assertTrue(mask.all())
        self.assertTrue((high == 48.5).all())
        self.assertTrue((low == 30).all())
        self.assertFalse(bounds.bounds(p, 2)[0].any())
        a = self.m.layers
        self.assertFalse(
            np.any(a["canal"] & (a["surface"] | a["portals"] | a["supports"]))
        )
