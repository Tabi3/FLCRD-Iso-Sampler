"""Demand between activity centers and assignment to conceptual services."""

from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from .growth import activity, expand
from .network import make_route, raster_routes

SCENARIOS = ("morning", "evening", "leisure_flow", "goods")
SPEED = {
    "intercity": 100,
    "metro": 54,
    "freight": 65,
    "highway": 72,
    "tram": 32,
    "active": 14,
}


def service_graph(routes, N, c):
    time = np.zeros((N, N))
    for r in routes:
        mode = r["mode"]
        # Average waiting and interchange overhead per service.
        delay = (
            (3 - 2 * c.transit_priority)
            if mode in ("tram", "metro", "intercity")
            else 1.6
        )
        v = r["length_m"] * 0.06 / SPEED[mode] + delay
        i, j = r["start"], r["end"]
        time[i, j] = time[j, i] = r["minutes"] = float(v)
    return sparse.csr_matrix(time)


def demand(a, nodes, k, t):
    n = len(nodes)

    def totals(field):
        # Aggregate each 192 m square by settlement so split zones conserve mass.
        ids = a["settlement"].astype("i")
        zones = (
            np.arange((len(ids) // 8) ** 2)
            .reshape(len(ids) // 8, -1)
            .repeat(8, 0)
            .repeat(8, 1)
        )
        bins = np.bincount(
            (zones * (k + 1) + ids).ravel(),
            weights=a[field].ravel(),
            minlength=(k + 1) * (len(ids) // 8) ** 2,
        )
        out = np.zeros(n)
        out[:k] = bins.reshape(-1, k + 1)[:, 1:].sum(0)
        if out.sum():
            out /= out.sum()
        for node in nodes[k:]:
            share = (
                0.08
                if field == "freight"
                and node["kind"] in ("port", "rail_gate", "road_gate")
                else 0.012
            )
            out[node["id"]] = share
        # A closed region with industry disabled still receives local deliveries.
        if not out.sum():
            return totals("population")
        return out / out.sum()

    pop, jobs, fun, goods = map(
        totals, ("population", "employment", "leisure", "freight")
    )

    def gravity(orig, dest, decay):
        attractiveness = dest[None, :] * np.exp(-t / decay)
        np.fill_diagonal(attractiveness, 0)
        return (
            orig[:, None]
            * attractiveness
            / np.maximum(1e-15, attractiveness.sum(1, keepdims=True))
        )

    od = np.array(
        [
            gravity(pop, jobs, 15),
            gravity(jobs, pop, 18),
            gravity(pop, fun, 11),
            gravity(goods, jobs, 24),
        ]
    )
    return od, pop


def assign(routes, times, od):
    t, prev = csgraph.shortest_path(times, return_predecessors=True)
    if not np.isfinite(t).all():
        raise ValueError("Disconnected regional service")
    flow = np.zeros((4, *t.shape))
    transfers = np.zeros(len(t))
    for i in range(len(t)):
        # Push destination loads back through each shortest-path tree.
        values = od[:, i].copy()
        for j in np.argsort(-t[i]):
            if i == j:
                continue
            u = prev[i, j]
            flow[:, u, j] += values[:, j]
            values[:, u] += values[:, j]
            if i != u:
                transfers[u] += values[:3, j].sum() / 3
    for route in routes:
        i, j = route["start"], route["end"]
        v = flow[:, i, j] + flow[:, j, i]
        route.update(zip(SCENARIOS, map(float, v)))
        route["load"] = float(v @ [0.35, 0.3, 0.2, 0.15])
    return t, transfers


def evaluate(routes, graph, od, pop, nodes):
    t = csgraph.shortest_path(graph)
    N = len(t)
    weights = np.tensordot([0.35, 0.3, 0.2, 0.15], od, axes=1)
    lengths = np.zeros_like(t)
    for r in routes:
        i, j = r["start"], r["end"]
        lengths[i, j] = lengths[j, i] = r["length_m"]
    xy = np.array([(r["x"], r["y"]) for r in nodes])
    direct = np.linalg.norm(xy[:, None] - xy, axis=2)
    ratio = csgraph.shortest_path(lengths) / np.maximum(1, direct)
    losses = []
    for r in routes:
        i, j = r["start"], r["end"]
        copy = graph.toarray()
        copy[i, j] = copy[j, i] = 0
        test = csgraph.shortest_path(copy)
        losses.append(float(weights[~np.isfinite(test)].sum()))
        r["disconnected_share"] = losses[-1]
        r["delay_if_removed"] = float(
            (weights * (np.minimum(120, test) - np.minimum(120, t))).sum()
        )
    # A physical closure can remove multiple services, including express overlays.
    spans = {}
    for route in routes:
        for j in route["crossings"]:
            key = tuple(sorted(route["cells"][j : j + 2]))
            spans.setdefault(key, []).append((route["start"], route["end"]))
    closures = []
    for banks, affected in spans.items():
        copy = graph.toarray()
        for i, j in affected:
            copy[i, j] = copy[j, i] = 0
        test = csgraph.shortest_path(copy)
        closures.append(
            {
                "bank_ids": banks,
                "services": len(affected),
                "disconnected_share": float(weights[~np.isfinite(test)].sum()),
                "extra_minutes_capped": float(
                    (weights * (np.minimum(120, test) - np.minimum(120, t))).sum()
                ),
            }
        )
    return {
        "span_closures": closures,
        "mean_minutes": float((weights * t).sum()),
        "circuity": float((ratio * weights).sum()),
        "accessible_population_15min": float(pop @ ((t <= 15) @ pop)),
        "cycle_rank": len(routes) - N + 1,
        "worst_disconnected_share": max(losses),
        "mean_transfers": float(sum(r["load"] for r in routes) - 1),
    }


def solve(a, c, nodes, k, dist, pred):
    n = len(a["eligible"]) // 2
    N = len(nodes)
    cells = [r["cell"] for r in nodes]
    pair = dist[:, cells]

    def route(i, j):
        return make_route(nodes, pred, int(i), int(j), n)

    tree = csgraph.minimum_spanning_tree(pair)
    routes = [route(i, j) for i, j in zip(*tree.nonzero())]
    radial = [route(0, j) for j in range(1, N)]
    previous = None
    history = []
    for iteration in range(5):
        start = perf_counter()
        city = expand(a, c, nodes, k, dist, routes)
        activity(a, c, nodes, k, city)
        graph = service_graph(routes, N, c)
        t = csgraph.shortest_path(graph)
        od, pop = demand(a, nodes, k, t)
        t, transfers = assign(routes, graph, od)
        change = (
            float(np.abs(pop - previous).sum() / 2) if previous is not None else 1.0
        )
        history.append(
            {
                "redistributed_share": change,
                "seconds": perf_counter() - start,
                "services": len(routes),
            }
        )
        if iteration == 4 or change < 0.02:
            break
        previous = pop
        # Rank direct links by saved person-minutes and demand on long detours.
        benefit = np.maximum(0, t - (pair * 0.06 / 50 + 1.5)) * od.sum(0)
        benefit += benefit.T.copy()
        benefit[graph.toarray() > 0] = 0
        candidates = np.triu(benefit, 1)
        added = 0
        for idx in np.argsort(-candidates.ravel()):
            i, j = divmod(int(idx), N)
            if candidates[i, j] < 0.002 or added >= max(
                1, round(N * 0.32 * c.transit_priority)
            ):
                break
            r = route(i, j)
            if r["length_m"] > c.max_travel_m:
                continue
            if r["mode"] == "tram" and candidates[i, j] > 0.06:
                r["mode"] = "metro"
            if service_graph([r], N, c)[i, j] >= t[i, j]:
                continue
            routes.append(r)
            added += 1
        if not added:
            break
    reference = service_graph(radial, N, c)
    assign(radial, reference, od)
    for i, r in enumerate(nodes):
        r["transfer_load"] = float(transfers[i])
        r["interchange"] = bool(
            graph.indptr[i + 1] - graph.indptr[i] >= 3 and transfers[i] > 0.005
        )
        r["origin_share"] = float(pop[i])
    for key in (*SCENARIOS, "load"):
        a[key] = raster_routes(routes, 2 * n, key)
    # Flag highly concentrated peak demand for future capacity design.
    peak = np.array([max(r["morning"], r["evening"]) for r in routes])
    for r, v in zip(routes, peak):
        r["capacity_review"] = bool(v > 2 * peak.mean())
    stats = {
        "peak_review_count": sum(r["capacity_review"] for r in routes),
        "iterations": history,
        "network": evaluate(routes, graph, od, pop, nodes),
        "radial": evaluate(radial, reference, od, pop, nodes),
    }
    return routes, graph, od, stats
