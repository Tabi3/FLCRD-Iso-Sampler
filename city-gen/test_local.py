import os
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import shapely as sh

from citygen.local import LocalConfig, LocalPlan


class ConfigTests(unittest.TestCase):
    def test_bounds(self):
        for kw in [{"approach": 0}, {"one_way": 1.1}, {"density": -1}]:
            with self.assertRaises(ValueError):
                LocalConfig(**kw)


class LocalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(os.environ.get("STAGE4", "stage4"))
        if not source.exists():
            raise unittest.SkipTest("Set STAGE4 to a Stage 4 ZIP or directory")
        cls.p = LocalPlan(source).generate()

    def test_widths(self):
        p = self.p
        self.assertTrue(p.routes)
        for r in p.routes:
            area = r["geom"].buffer(r["width"] / 2, cap_style="flat")
            l, b, h, t = np.floor(np.array(area.bounds) / 6).astype(int)
            y, x = np.mgrid[b : t + 1, l : h + 1]
            mask = p.blocked[p.n - 1 - y, x]
            boxes = sh.box(x[mask] * 6, y[mask] * 6, x[mask] * 6 + 6, y[mask] * 6 + 6)
            self.assertFalse(sh.intersects(area, boxes).any())
            self.assertFalse(len(p.doors.query(area, predicate="intersects")))

    def test_ties(self):
        p = self.p
        for r in p.routes:
            self.assertLess(abs(r["bearing"] / 15 - round(r["bearing"] / 15)), 1e-6)
            self.assertLessEqual(r["grade"], 0.065 if r["width"] == 10 else 0.083)
            for k, dist, key, pt in [
                (r["from_road"], r["s"], r["start"], 0),
                (r["to_road"], r["t"], r["end"], 1),
            ]:
                self.assertGreaterEqual(
                    min(dist, p.lines[k].length - dist), p.c.approach
                )
                np.testing.assert_allclose(
                    p.graph.nodes[key]["xyz"], r["geom"].coords[pt], atol=0.001
                )
                self.assertGreaterEqual(p.graph.degree[key], 3)

    def test_routes(self):
        p = self.p
        for r in p.routes:
            u, v = r["start"], r["end"]
            self.assertIn("walk", p.graph[u][v])
            if r["kind"] == "alley":
                self.assertFalse(p.delivery.has_edge(u, v))
            else:
                self.assertTrue(p.delivery.has_edge(u, v))
                self.assertEqual(p.delivery.has_edge(v, u), not r["one_way"])
                self.assertTrue(nx.has_path(p.delivery, v, u))
        for k, t in p.before.items():
            self.assertLessEqual(p.after[k], t + 1e-6)

    def test_reservations(self):
        p = self.p
        tree = sh.STRtree(
            [r["geom"].buffer(r["width"] / 2, cap_style="flat") for r in p.routes]
        )
        for i, q in p.reserved.items():
            self.assertTrue(q.is_valid)
            self.assertGreaterEqual(q.area, p.plots[i].area * 0.74)
            self.assertGreaterEqual(sh.area(sh.get_parts(q)).min(), 360)
            nearby = tree.geometries[tree.query(q)]
            self.assertLess(sh.area(sh.intersection(nearby, q)).sum(), 1e-6)
