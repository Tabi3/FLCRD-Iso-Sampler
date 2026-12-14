import unittest
from dataclasses import replace

import networkx as nx
import numpy as np

from citygen.geography import Geography, GeographyConfig
from citygen.geography.analysis import climate
from citygen.geography.graphs import Grid


class GeographyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = GeographyConfig(resolution_m=24)
        cls.g = Geography.generate(cls.c)

    def test_repeatable(self):
        other = Geography.generate(self.c)
        for k, v in self.g.layers.items():
            np.testing.assert_array_equal(v, other.layers[k], err_msg=k)

    def test_season(self):
        a = self.g.layers
        other = dict(a)
        climate(other, replace(self.c, seasonal_wind_reversal=False))
        for key in ("ocean", "elevation", "wet_east", "solar"):
            np.testing.assert_array_equal(a[key], other[key])
        self.assertLess(np.mean(a["dry_east"] * other["dry_east"]), 0)

    def test_windows(self):
        left = self.g.window(2040, 3984, resolution_m=6)
        right = self.g.window(3576, 3984, resolution_m=6)
        for k, v in left.layers.items():
            np.testing.assert_array_equal(
                v[:, 256:], right.layers[k][:, :256], err_msg=k
            )
        for k in ("ocean", "receiver", "watershed", "preserve"):
            np.testing.assert_array_equal(
                left.layers[k], self.g.layers[k].ravel()[left.layers["parent_node"]]
            )
        with self.assertRaises(ValueError):
            self.g.window(-1, 0)

    def test_marine(self):
        a = self.g.layers
        self.assertFalse(np.any(a["navigable"] & (a["bathymetry"] < 15)))
        self.assertTrue(np.any(a["navigable"] & a["entrance"]))
        graph = self.g.graph("marine")
        self.assertIs(graph, self.g.graph("marine"))
        k = round(graph.step / self.c.resolution_m)
        y, x = np.unravel_index(graph.main, graph.shape)
        self.assertTrue(a["harbor"][y * k + k // 2, x * k + k // 2].any())

    def test_path(self):
        grid = Grid(self.g.layers, self.c, spacing=384)
        ref = nx.from_scipy_sparse_array(grid.cost)
        for start, end in np.random.default_rng(9).choice(grid.main, (12, 2)):
            cost, nodes = grid.path(int(start), int(end))
            self.assertAlmostEqual(cost, nx.dijkstra_path_length(ref, start, end))
            self.assertAlmostEqual(cost, nx.path_weight(ref, nodes, "weight"))
        invalid = np.flatnonzero(~grid.valid)[0]
        self.assertEqual(grid.path(invalid, end), (np.inf, []))


if __name__ == "__main__":
    unittest.main()
