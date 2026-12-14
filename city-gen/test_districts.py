import os
import unittest

import networkx as nx
import numpy as np
from shapely.geometry import shape

from citygen.districts import DistrictConfig, DistrictPlan, load_infrastructure
from citygen.districts.export import features
from citygen.geography import Geography
from citygen.infrastructure import Infrastructure
from citygen.regional import RegionalPlan


class DistrictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if "STAGE3" in os.environ:
            m = load_infrastructure(*(os.environ[f"STAGE{j}"] for j in (1, 2, 3)))
        else:
            m = Infrastructure.generate(RegionalPlan.generate(Geography.generate()))
        cls.p = DistrictPlan.generate(
            m, DistrictConfig(layout=os.getenv("TEST_LAYOUT", "hybrid"))
        )

    def test_protection(self):
        p = self.p
        a = p.layers
        np.testing.assert_array_equal(
            a["elevation"][a["fixed"]], a["infrastructure"][a["fixed"]]
        )
        np.testing.assert_array_equal(
            a["infrastructure"], p.infrastructure.layers["elevation"]
        )
        np.testing.assert_allclose(
            a["elevation"] - a["infrastructure"], a["fill"] - a["cut"]
        )
        self.assertFalse((a["road"] & (a["water"] | a["protected"])).any())
        sea = p.infrastructure.plan.geography.layers["ocean"]
        self.assertEqual(a["catchment"][sea].sum(), (~sea).sum())

    def test_steps(self):
        p = self.p
        a = p.layers
        self.assertGreater(a["retaining"].sum(), 0)
        self.assertGreater(len(p.terraces), 0)
        for b in p.terraces:
            self.assertAlmostEqual(
                np.hypot(b["east_grade"], b["north_grade"]),
                p.config.drainage_grade,
                places=6,
            )
            self.assertAlmostEqual(p.polygons[b["id"]].area, b["area_m2"])
            self.assertEqual(b["served"], f"bench/{b['id']}" in p.graph)
        self.assertTrue(np.all(a["orientation"] % p.config.orientation_step == 0))

    def test_access(self):
        p = self.p
        self.assertTrue(nx.is_connected(p.graph))
        self.assertTrue(all(v["served"] for v in p.roads))
        for r in p.roads:
            if r["kind"] != "incline":
                self.assertLessEqual(r["grade"], p.config.max_grade + 1e-5)
            for k in [0, -1]:
                self.assertAlmostEqual(
                    r["height"][k], p.graph.nodes[r["nodes"][k]]["xyz"][2]
                )
        expected = nx.single_source_dijkstra_path_length(
            p.graph, "hub/0", weight="minutes"
        )
        for b in p.terraces[::77]:
            if b["served"]:
                key = f"bench/{b['id']}"
                t, path = p.path("hub/0", key)
                self.assertAlmostEqual(t, expected[key])
                self.assertAlmostEqual(t, nx.path_weight(p.graph, path, "minutes"))

    def test_geometry(self):
        self.assertTrue(all(shape(v["geometry"]).is_valid for v in features(self.p)))
        self.assertAlmostEqual(
            sum(d["geometry"].area for d in self.p.districts),
            sum(t["geometry"].area for t in self.p.cells),
            delta=100,
        )
        if self.p.config.layout == "graph":
            self.assertTrue(all(t["kind"] == "graph" for t in self.p.cells))
        else:
            self.assertTrue(any(t["kind"] == "voronoi" for t in self.p.cells))

    def test_graph_search(self):
        from citygen.districts.growth import optimize

        p = self.p
        config = DistrictConfig(layout="graph", graph_trials=4)
        zone = max(p.districts, key=lambda d: d["geometry"].area)
        a = dict(p.layers)
        if "field_axis" not in a:
            a["field_axis"] = np.zeros_like(a["water"], dtype=int)

        def run():
            cells, anchors, history = optimize([zone], p.infrastructure, a, config)
            return [t["geometry"].wkb for t in cells], anchors, history

        first = run()
        self.assertEqual(first, run())
        for h in p.search or first[2]:
            winner = min(h["trials"], key=lambda t: t["score"])
            self.assertEqual(h["winner"], winner["trial"])
        if p.config.layout == "graph":
            self.assertEqual(len(p.search), len(p.districts))
            self.assertLessEqual(p.stats["optimized_station_links"], p.station_budget)
            m = p.stats["mobility"]
            self.assertGreaterEqual(
                m["walk15_bench_population_share"], m["walk15_before_spurs"]
            )
            self.assertTrue(
                all(l["access_gain"] > 0 for l in p.links if "access_gain" in l)
            )

    def test_detail_alignment(self):
        p = self.p
        for key in ("terraced", "elevation", "terrace_id", "district", "road"):
            left = p.window(key, 5400, 9000, 768)
            right = p.window(key, 5784, 9000, 768)
            np.testing.assert_array_equal(left[:, 256:], right[:, :256], err_msg=key)
        with self.assertRaises(ValueError):
            p.window("road", -10, 10)
        with self.assertRaises(ValueError):
            DistrictConfig(orientation_step=7)

    def test_frontage_and_ownership(self):
        p = self.p
        a = p.layers
        ids = a["plot_id"]
        mask = ids > 0
        self.assertFalse(np.any(mask & (a["fixed"] | a["road"])))
        parents = np.array([0] + [b["cell"] + 1 for b in p.plots])
        np.testing.assert_array_equal(parents[ids[mask]], a["cell_id"][mask])
        np.testing.assert_array_equal(a["elevation"][mask], a["terraced"][mask])
        for b in p.plots:
            x, y = b["frontage_point"]
            row, col = int(len(ids) - y / 6), int(x / 6)
            self.assertEqual(ids[row, col], b["id"])
            self.assertGreaterEqual(b["area_m2"], p.config.min_bench_m2)
            self.assertIn(
                b["frontage_road"] + 1,
                a["street_id"][max(0, row - 2) : row + 3, max(0, col - 2) : col + 3],
            )
            self.assertNotEqual(p.roads[b["frontage_road"]]["kind"], "incline")

    def test_plot_first(self):
        from dataclasses import replace

        from citygen.districts.plots import subdivide
        from citygen.districts.terrain import terraces

        p = self.p
        a = p.layers.copy()
        c = replace(p.config, terrace_intensity=0, terrace_step=12)
        plots = subdivide(p.infrastructure, a, c, p.cells, p.districts, p.roads)
        self.assertEqual(plots, p.plots)
        self.assertEqual(terraces(a, c, plots), [])
        np.testing.assert_array_equal(a["terraced"], a["infrastructure"])
        np.testing.assert_array_equal(a["plot_id"], p.layers["plot_id"])
        large = subdivide(
            p.infrastructure,
            a,
            replace(c, plot_scale=1.6),
            p.cells,
            p.districts,
            p.roads,
        )
        self.assertLess(len(large), len(plots))

    def test_shared_drainage_plane(self):
        p = self.p
        a = p.layers
        groups = a["grading_group"]
        self.assertTrue(np.array_equal(groups > 0, a["plot_id"] > 0))
        grades = {}
        for b in p.terraces:
            slope = (b["east_grade"], b["north_grade"])
            self.assertEqual(grades.setdefault(b["grading_group"], slope), slope)
            for key in b["adjacent"]:
                self.assertEqual(
                    p.terraces[key - 1]["grading_group"], b["grading_group"]
                )
        g = p.stats["grading"]
        self.assertGreater(g["neighbor_pairs"], 0)
        self.assertLessEqual(
            g["max_border_sample_difference_m"],
            2 * p.config.terrace_step * p.config.terrace_intensity
            + 6 * p.config.drainage_grade
            + 0.001,
        )
        self.assertLess(g["median_plot_difference_m"], 1)
        self.assertEqual(p.stats["hydrology"]["plot_ponding_m2"], 0)

    def test_spill_adjustment(self):
        from citygen.districts.terrain import terraces

        n = 16
        z = np.full((n, n), 8, dtype="f")
        z[:, 0] = 0
        ids = np.zeros_like(z, dtype="i")
        ids[4:12, 4:8] = 1
        ids[4:12, 8:12] = 2
        z[ids > 0] = 3
        a = {"plot_id": ids, "infrastructure": z, "elevation": z, "original": z}
        records = terraces(
            a,
            DistrictConfig(terrace_step=0),
            [{"id": 1, "street_height_m": 3}, {"id": 2, "street_height_m": 3}],
            z == 0,
        )
        self.assertGreater(a["elevation"][ids > 0].min(), 8)
        self.assertEqual(records[0]["spill_raise_m"], records[1]["spill_raise_m"])
        np.testing.assert_array_equal(a["elevation"][ids == 0], z[ids == 0])

    def test_orthogonal_steps(self):
        p = self.p
        a = p.layers
        ids = a["plot_id"]
        codes = np.array([0] + [b["tier"] + 2 for b in p.terraces])
        np.testing.assert_array_equal(codes[ids], a["tread"])
        self.assertTrue(a["riser"].any())
        self.assertFalse((a["riser"] & (a["road"] | a["fixed"])).any())
        for b in p.terraces:
            phi = np.degrees(np.arctan2(b["north_grade"], b["east_grade"]))
            self.assertAlmostEqual(
                phi / p.config.orientation_step, round(phi / p.config.orientation_step)
            )

    def test_street_bearings(self):
        from citygen.districts.roads import aligned

        control = np.array([[0, 0], [53, 23], [50, -20], [60, -20], [-17, 30]], float)
        path = aligned(control)
        for endpoint in control:
            self.assertTrue((path == endpoint).all(axis=1).any())
        delta = np.diff(path, axis=0)
        bearings = np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) / 15
        np.testing.assert_allclose(bearings, np.round(bearings), atol=1e-8)
        self.assertEqual(self.p.stats["allocation"]["off_axis_straight_runs"], 0)

    def test_rectangular_allocation(self):
        from shapely import Polygon, box

        from citygen.districts.plots import divide
        from citygen.districts.quality import plot_shapes

        y, x = np.mgrid[:20, :20]
        land = np.ones_like(x, bool)
        street = (x == 0) | (x == 19) | (y == 0) | (y == 19)
        lots = list(divide(land, street, (x * 6 + 3, y * 6 + 3), 100, 25, aspect=1))
        self.assertEqual([int(q.sum()) for q in lots], [100] * 4)
        np.testing.assert_array_equal(np.sum(lots, axis=0), land)
        _, _, _, square = plot_shapes(
            [box(0, 0, 10, 10), box(0, 0, 2, 10), Polygon([(0, 0), (10, 0), (10, 10)])]
        )
        self.assertEqual(square.tolist(), [True, False, False])
        a = self.p.layers
        self.assertAlmostEqual(
            float(a["near_square"].sum()) * 36e-6,
            self.p.stats["allocation"]["square_area_km2"],
        )

    def test_separate_cell_and_plot_targets(self):
        from citygen.districts.plots import divide

        y, x = np.mgrid[:20, :20]
        plots = list(
            divide(
                x >= 0, (x == 0) | (x == 19), (x * 6 + 3, y * 6 + 3), 200, 25, aspect=2
            )
        )
        self.assertEqual(len(plots), 2)
        for part in plots:
            dims = sorted([int(np.ptp(q[part])) + 1 for q in (x, y)])
            self.assertEqual(dims, [10, 20])
        with self.assertRaises(ValueError):
            DistrictConfig(plot_aspect=0.5)
        p = self.p
        self.assertFalse(np.any(p.layers["square_cell"] & (p.layers["cell_id"] == 0)))
        self.assertAlmostEqual(
            float(p.layers["rectangular_plot"].sum()) * 36e-6,
            p.stats["allocation"]["rectangular_plot_area_km2"],
        )

    def test_canal_footprints(self):
        from citygen.infrastructure.canals import audit

        p = self.p
        a = p.layers
        self.assertFalse((a["canal"] & (a["road"] | (a["plot_id"] > 0))).any())
        if a["canal"].any():
            y, x = np.argwhere(a["canal"])[0]
            center = np.array([x + 0.5, len(a["canal"]) - y - 0.5]) * 6
            road = {
                "points": center + [[8, -4], [8, 4]],
                "width": 18,
                "kind": "arterial",
            }
            with self.assertRaisesRegex(ValueError, "footprint reaches canal"):
                audit(p.infrastructure, [road], [])
