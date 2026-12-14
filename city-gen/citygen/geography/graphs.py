"""Cached eight-neighbour metric graphs and sampled resistor-network loads."""

import platform
import resource
import time

import numpy as np
from scipy import ndimage as nd
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import factorized


class Grid:
    def __init__(self, a, c, spacing=48, marine=False):
        n = len(a["elevation"])
        k = max(1, round(spacing / c.resolution_m))
        while n % k:
            k -= 1
        m = n // k
        self.step = k * c.resolution_m
        self.shape = (m, m)

        def block(key):
            return a[key].reshape(m, k, m, k)

        if marine:
            valid = block("navigable").all(axis=(1, 3))
            friction = 1 + 0.25 * block("exposure").mean(axis=(1, 3))
        else:
            valid = ~(block("ocean").any(axis=(1, 3)) | block("lake").any(axis=(1, 3)))
            # Freshwater river crossings represent a costly potential connection.
            friction = (
                1
                + 5 * block("river").any(axis=(1, 3))
                + block("slope").mean(axis=(1, 3)) * 0.015
            )
        self.valid = valid
        z = block("elevation").mean(axis=(1, 3)).ravel()
        ids = np.arange(m * m, dtype="i").reshape(m, m)
        rows = []
        cols = []
        weights = []
        for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            i = ids[: m - dy, max(0, -dx) : m - max(0, dx)]
            j = ids[dy:, max(0, dx) : m - max(0, -dx)]
            use = valid.ravel()[i] & valid.ravel()[j]
            if dx and dy:
                use &= valid.ravel()[i + dx] & valid.ravel()[i + m]
            i, j = i[use], j[use]
            d = self.step * np.hypot(dx, dy)
            cost = d * 0.5 * (friction.ravel()[i] + friction.ravel()[j])
            if not marine:
                cost += 4 * abs(z[i] - z[j]) + 18 * (z[i] - z[j]) ** 2 / d
            rows.append(i)
            cols.append(j)
            weights.append(cost)
        self.cost = sparse.csr_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
            shape=(m * m, m * m),
        )
        self.cost = self.cost + self.cost.T
        _, labels = csgraph.connected_components(self.cost, directed=False)
        self.labels = labels
        if not valid.any():
            raise ValueError("No valid traversal nodes")
        self.main = np.flatnonzero(
            labels == np.bincount(labels[valid.ravel()]).argmax()
        )

    def path(self, start, end):
        """Return impedance and row-major node IDs. Missing paths return infinity."""
        if (
            not self.valid.flat[start]
            or not self.valid.flat[end]
            or self.labels[start] != self.labels[end]
        ):
            return np.inf, []
        dist, prev = csgraph.dijkstra(
            self.cost, indices=start, return_predecessors=True
        )
        path = [end]
        while path[-1] != start:
            path.append(int(prev[path[-1]]))
        return float(dist[end]), path[::-1]

    def currents(self, seed, pairs=32):
        # Unit current per sampled pair. Resistance equals edge impedance.
        G = self.cost[self.main][:, self.main].copy()
        G.data = 1 / G.data
        L = csgraph.laplacian(G).tocsc()
        solve = factorized(L[:-1, :-1])
        edges = sparse.triu(G, k=1).tocoo()
        load = np.zeros(len(self.main))
        rng = np.random.default_rng([seed, 402])
        for _ in range(pairs):
            i, j = rng.choice(len(load), 2, replace=False)
            b = np.zeros(len(load))
            b[i], b[j] = 1, -1
            v = np.r_[solve(b[:-1]), 0.0]
            flow = np.abs((v[edges.row] - v[edges.col]) * edges.data)
            for ids in (edges.row, edges.col):
                load += np.bincount(ids, weights=flow, minlength=len(load)) * 0.5
            load[[i, j]] -= 0.5
        result = np.zeros(self.shape, "f")
        result.flat[self.main] = np.maximum(load / pairs, 0)
        return result

    def benchmark(self, seed, pairs=1000):
        import scipy

        rng = np.random.default_rng([seed, 403])
        queries = rng.choice(self.main, size=(pairs, 2))
        elapsed = []
        ratios = []
        costs = []
        for i, j in queries:
            t = time.perf_counter()
            cost, path = self.path(int(i), int(j))
            elapsed.append((time.perf_counter() - t) * 1000)
            if i == j:
                continue
            y, x = np.unravel_index(path, self.shape)
            direct = np.hypot(y[-1] - y[0], x[-1] - x[0])
            ratios.append(np.hypot(np.diff(y), np.diff(x)).sum() / direct)
            costs.append(cost)
        t = time.perf_counter()
        for group in np.array_split(queries, max(1, pairs // 16)):
            csgraph.dijkstra(self.cost, indices=group[:, 0])
        batch = time.perf_counter() - t
        G = self.cost
        return {
            "queries": pairs,
            "median_ms": float(np.median(elapsed)),
            "p95_ms": float(np.percentile(elapsed, 95)),
            "batch_queries_per_second": pairs / batch,
            "mean_circuity": float(np.mean(ratios)),
            "mean_impedance_m": float(np.mean(costs)),
            "csr_bytes": sum(v.nbytes for v in (G.data, G.indices, G.indptr)),
            "reachable_fraction": len(self.main) / int(self.valid.sum()),
            "valid_nodes": int(self.valid.sum()),
            "cycle_rank": int(G[self.main].nnz // 2 - len(self.main) + 1),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        }


def graph_layers(a, c, grid):
    g = grid.cost
    m = len(grid.valid)
    anchors = grid.main[np.linspace(0, len(grid.main) - 1, 12, dtype=int)]
    distances = csgraph.dijkstra(g, indices=anchors)[:, grid.main]
    reach = np.zeros(m * m, "f")
    reach[grid.main] = 1 / (1 + distances.mean(axis=0) / c.size_m)
    reduced = Grid(a, c, 192)
    flux = reduced.currents(c.seed)
    n = c.n
    degree = np.diff(g.indptr).reshape(m, m).astype("B")
    fields = {
        "accessibility": reach.reshape(m, m),
        "redundancy": degree,
        "bottlenecks": flux,
        "connectivity": grid.labels.reshape(m, m).astype("i") + 1,
        "traversal_cost": np.asarray(g.sum(axis=1)).reshape(m, m).astype("f")
        / np.maximum(degree, 1),
    }
    for key, data in fields.items():
        a[key] = nd.zoom(data, n / len(data), order=0 if data.dtype.kind != "f" else 1)
        a[key][a["ocean"] | a["lake"]] = 0
