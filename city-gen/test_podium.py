import json
import os
import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import shapely as sh
from PIL import Image

from citygen.podium import DeckConfig, Podiums, offsets
from citygen.podium_export import export


class Rules(unittest.TestCase):
    def test_solar(self):
        np.testing.assert_allclose(offsets(0), [[-1, 0], [0, 0], [1, 0]], atol=1e-10)
        self.assertGreater(offsets(14)[1, 1], 0)

    def test_config(self):
        with self.assertRaises(ValueError):
            DeckConfig(lift=5)


class DeckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = [Path(os.getenv("STAGE4", "stage4")), Path(os.getenv("STAGE5", "stage5"))]
        if not all(q.exists() for q in src):
            raise unittest.SkipTest("Provide STAGE4 and STAGE5 exports")
        cls.p = Podiums(*src).generate()
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.out = Path(folder.name)
        cls.stats = export(cls.p, cls.out)

    def test_fit(self):
        p = self.p
        self.assertTrue(p.sites)
        for j, q in enumerate(p.sites):
            deck = q["deck"]
            wings = sh.union_all(q["supports"])
            self.assertGreaterEqual(wings.area / deck.area, p.c.min_bearing)
            self.assertTrue(wings.buffer(p.c.reach).covers(deck))
            self.assertFalse(len(p.blocks.query(wings, predicate="intersects")))
            self.assertGreaterEqual(q["clearance"], 9)
            self.assertTrue(
                all(deck.distance(other["deck"]) > p.c.spacing for other in p.sites[:j])
            )
            y, x, e, n = p.grid(deck, 6)
            mask = p.hard[y, x]
            boxes = sh.box(e[mask] - 3, n[mask] - 3, e[mask] + 3, n[mask] + 3)
            self.assertFalse(sh.intersects(deck, boxes).any())

    def test_buildable(self):
        for q in self.p.sites:
            for wing, lot in zip(q["supports"], q["lots"]):
                self.assertTrue(q["deck"].covers(lot))
                self.assertGreaterEqual(lot.intersection(wing).area, 0.55 * lot.area)
                self.assertLess(lot.intersection(q["service"]).area, 1e-6)
                self.assertLess(lot.intersection(q["garden"]).area, 1e-6)
            for core, *_ in q["lifts"]:
                self.assertTrue(any(wing.covers(core) for wing in q["supports"]))
                self.assertTrue(all(lot.disjoint(core) for lot in q["lots"]))

    def test_independent_access(self):
        for graph in (self.p.walk, self.p.delivery):
            for i, site in enumerate(self.p.sites, 1):
                sub = nx.DiGraph() if graph["directed"] else nx.Graph()
                for edge in graph["edges"]:
                    if edge.get("deck") == i:
                        sub.add_edge(edge["u"], edge["v"])
                for j, tap in enumerate(site["pair"]):
                    self.assertIn(tap, self.p.times)
                    self.assertNotIn(tap, self.p.taps)
                    g = sub.copy()
                    g.remove_node(f"deck/{i}/lobby/{1 - j}")
                    for k in range(4):
                        key = f"deck/{i}/lot/{k}"
                        self.assertTrue(
                            nx.has_path(g, tap, key) and nx.has_path(g, key, tap)
                        )

    def test_layers(self):
        def layer(name):
            return np.array(Image.open(self.out / (name + ".png")))

        np.testing.assert_array_equal(layer("deck_z") > 0, layer("deck_id") > 0)
        np.testing.assert_array_equal(
            layer("shade_count"),
            sum(layer("shade_" + h).astype(int) for h in ("09", "12", "15")),
        )
        self.assertFalse(np.any((layer("support") > 0) & (layer("shade_count") > 0)))
        features = json.loads((self.out / "platforms.geojson").read_text())["features"]
        for f in features:
            self.assertTrue(sh.geometry.shape(f["geometry"]).is_valid)

    def test_outage(self):
        p = self.p
        for i, site in enumerate(p.sites, 1):
            for graph in (p.walk, p.delivery):
                sub = nx.DiGraph() if graph["directed"] else nx.Graph()
                for edge in graph["edges"]:
                    if edge.get("deck") == i and edge["kind"] != "lift":
                        sub.add_edge(edge["u"], edge["v"], kind=edge["kind"])
                for k in range(4):
                    key = f"deck/{i}/lot/{k}"
                    self.assertTrue(
                        any(
                            tap in sub
                            and nx.has_path(sub, tap, key)
                            and nx.has_path(sub, key, tap)
                            for tap in site["pair"]
                        )
                    )
                if graph is p.walk:
                    for tap in site["pair"]:
                        self.assertTrue(nx.has_path(sub, tap, key))
                    ramp = nx.subgraph_view(
                        sub,
                        filter_edge=lambda a, b, sub=sub: sub[a][b]["kind"] != "stair",
                    )
                    self.assertTrue(
                        any(nx.has_path(ramp, tap, key) for tap in site["pair"])
                    )
        self.assertFalse(
            any(
                e.get("kind") in ("lift", "incline", None)
                for _, _, e in p.passive.edges(data=True)
            )
        )
        self.assertTrue(set(p.roll_times).issubset(p.walk_times))

    def test_passive_geometry(self):
        p = self.p
        for r in p.passages:
            for index, k in [(0, "start"), (-1, "end")]:
                np.testing.assert_allclose(
                    r["path"][index], p.walk["nodes"][r[k]]["xyz"], atol=0.001
                )
            if r["kind"] in ("graded_path", "cycle_ramp", "switchback", "garden_path"):
                self.assertLessEqual(r["grade"], p.c.roll_grade + 1e-7)
            if r["kind"] == "service_ramp":
                self.assertLessEqual(r["grade"], 0.10)
        for site in p.sites:
            self.assertEqual(len(site["backup"]), 4)
            for lot in site["lots"]:
                self.assertLess(lot.intersection(site["openings"]).area, 1e-6)
