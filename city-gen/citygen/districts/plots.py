"""Street-facing subdivision in the local coordinate frame of each arterial cell."""

import numpy as np
import shapely as sh
from scipy import ndimage as nd

# Nominal frontage in metres before transit and density adjustments.
WIDTH = {
    "core": 54,
    "business": 72,
    "mixed": 48,
    "dense": 42,
    "residential": 48,
    "hillside": 42,
    "research": 96,
    "civic": 108,
    "industry": 120,
    "logistics": 144,
    "recreation": 120,
    "periphery": 72,
}


def split_cost(area, w, h, target, aspect):
    """Predict a rectangular array of equal plots on one side of a cut."""
    fill = np.minimum(1, area * 36 / (w * h))
    count = np.maximum(1, np.rint(area / target))

    # Evaluate both orientations of a rectangular packing.
    def error(ratio):
        cols = np.clip(np.rint(np.sqrt(count * w / (h * ratio))), 1, count)
        rows = np.maximum(1, np.rint(count / cols))
        return abs(np.log(w * rows / (h * cols * ratio))) + 0.5 * abs(
            np.log(cols * rows / count)
        )

    loss = np.minimum(error(aspect), error(1 / aspect))
    return (1 - fill) * 3 + loss * 1.25 + abs(np.log(area / (count * target))) * 0.85


def partition(mask, frontage, axes, target, minimum, aspect=1.75):
    """Rank all modular cuts using prefix extents. Reject landlocked children."""
    n = int(mask.sum())
    contacts = frontage[mask]
    if n < minimum or contacts.sum() < 3:
        return
    candidates = []
    if n >= max(2 * minimum, 1.5 * target):
        for axis, other in (axes, axes[::-1]):
            along = axis[mask]
            order = np.argsort(along)
            u, v = along[order], other[mask][order]
            splits = np.arange(np.ceil((u[0] + 18) / 6) * 6, u[-1] - 17, 6)
            k = np.searchsorted(u, splits)
            access = contacts[order].cumsum()[k - 1]
            good = (
                (k >= minimum)
                & (n - k >= minimum)
                & (access >= 3)
                & (access <= contacts.sum() - 3)
            )
            k, splits = k[good], splits[good]
            if not k.size:
                continue

            def extent(values):
                return np.maximum.accumulate(values) - np.minimum.accumulate(values) + 6

            left = split_cost(k, u[k - 1] - u[0] + 6, extent(v)[k - 1], target, aspect)
            right = split_cost(
                n - k, u[-1] - u[k] + 6, extent(v[::-1])[n - k - 1], target, aspect
            )
            cost = (left * k + right * (n - k)) / n + 0.28 * abs(2 * k / n - 1)
            candidates.extend((score, axis, cut) for score, cut in zip(cost, splits))
        for _, axis, cut in sorted(candidates, key=lambda t: t[0]):
            left = mask & (axis < cut)
            right = mask & ~left
            if nd.label(left)[1] != 1 or nd.label(right)[1] != 1:
                continue
            children = [
                q
                for part in (left, right)
                for q in partition(part, frontage, axes, target, minimum, aspect)
            ]
            # Avoid subdividing a well proportioned lot into thin strips.
            if n < 1.94 * target and score(
                [mask], axes, target, aspect, frontage
            ) >= score(children, axes, target, aspect, frontage):
                yield mask
            else:
                yield from children
            return
    yield mask


def score(parts, axes, target, aspect, frontage):
    value = 0.0
    for side in parts:
        n = side.sum()
        w, h = (np.ptp(q[side]) + 6 for q in axes)
        fill = min(1, 36 * n / (w * h))
        ratio = max(w, h) / min(w, h)
        # Prefer frontage on the short side. A corner may front both axes.
        contact = side & frontage
        depth_axis = axes[int(h > w)]
        front_penalty = np.ptp(depth_axis[contact]) / max(w, h)
        value += n * (
            2.3 * fill
            - 1.4 * abs(np.log(ratio / aspect))
            - 0.95 * abs(np.log(n / target))
            - 0.25 * front_penalty
        )
    return value


def divide(mask, frontage, axes, target, minimum, aspect=1.75):
    """Choose a common rectangular frame for each connected development site."""
    if mask.sum() < minimum or frontage[mask].sum() < 3:
        return
    # Aim at whole equal-area modules within each connected site.
    target = mask.sum() / max(1, round(mask.sum() / max(minimum, target)))
    best = -np.inf
    # Test district axes plus the best fitting orthogonal 15-degree frame.
    frames = []
    for degrees in (0, 15, -15, 30, -30, 45):
        angle = np.radians(degrees)
        u, v = np.cos(angle), np.sin(angle)
        x, y = axes
        frame = (x * u + y * v, y * u - x * v)
        frames.append((np.prod([np.ptp(q[mask]) + 6 for q in frame]), frame))
    winner = min(range(len(frames)), key=lambda k: frames[k][0])
    for index in dict.fromkeys([0, winner]):
        frame = frames[index][1]
        parts = list(partition(mask, frontage, frame, target, minimum, aspect))
        quality = score(parts, frame, target, aspect, frontage)
        if quality > best:
            best = quality
            result = parts
    yield from result


def subdivide(m, a, c, cells, zones, roads):
    n = len(a["urban"])
    cell_id = a["cell_id"] = np.zeros((n, n), "i")
    plot_id = a["plot_id"] = np.zeros_like(cell_id)
    # Reserve stacked infrastructure as well. Unlimited cut and fill could
    # otherwise expose deep tunnels or bury high decks.
    free = a["urban"] & ~a["fixed"] & ~nd.binary_dilation(a["road"])
    for mode in ("rail", "highway", "metro", "tram", "active"):
        if mode in m.layers:
            free &= ~m.layers[mode]
    # Walk two grid steps from a street edge, never across a protected pixel.
    street = a["street_id"].copy()
    street[np.isin(street, [r["id"] + 1 for r in roads if r["kind"] == "incline"])] = 0
    allowed = ~(a["protected"] | a["water"])
    source = np.where(street, np.arange(n * n, dtype="i").reshape(n, n) + 1, 0)
    for _ in range(2):
        near = nd.maximum_filter(source, footprint=nd.generate_binary_structure(2, 1))
        source = np.where((source == 0) & allowed, near, source)
    plots = []
    for i, cell in enumerate(cells):
        face = cell["geometry"]
        xmin, ymin, xmax, ymax = face.bounds
        sl = np.s_[
            max(0, int(n - ymax / 6)) : min(n, int(n - ymin / 6) + 1),
            max(0, int(xmin / 6)) : min(n, int(xmax / 6) + 1),
        ]
        y, x = np.mgrid[sl]
        east, north = (x + 0.5) * 6, (n - y - 0.5) * 6
        inside = sh.contains_xy(face, east, north) & (cell_id[sl] == 0)
        cell_id[sl][inside] = i + 1
        zone = zones[cell["district"] - 1]
        angle = np.radians(zone["angle"])
        u, v = np.cos(angle), np.sin(angle)
        axes = (east * u + north * v, north * u - east * v)
        take = inside & free[sl]
        if not take.any():
            continue
        transit = float(
            m.plan.layers["transit_access"][y[take] // 4, x[take] // 4].mean()
        )
        width = (
            WIDTH[zone["kind"]]
            * c.plot_scale
            * (1 - 0.22 * c.transit_priority * transit)
        )
        frontage = source[sl] > 0
        pieces, count = nd.label(take)
        for j in range(1, count + 1):
            for part in divide(
                pieces == j,
                frontage,
                axes,
                1.65 * (width / 6) ** 2,
                c.min_bench_m2 / 36,
                c.plot_aspect,
            ):
                contact = part & frontage
                targets = source[sl][contact] - 1
                road_ids = street.flat[targets] - 1
                road = int(np.bincount(road_ids).argmax())
                candidates = np.flatnonzero(road_ids == road)
                pts = np.column_stack((east[contact], north[contact]))
                k = candidates[
                    np.linalg.norm(
                        pts[candidates] - pts[candidates].mean(0), axis=1
                    ).argmin()
                ]
                key = len(plots) + 1
                plot_id[sl][part] = key
                plots.append(
                    {
                        "id": key,
                        "cell": i,
                        "district": cell["district"],
                        "use": zone["kind"],
                        "area_m2": int(part.sum()) * 36,
                        "frontage_road": road,
                        "frontage_point": pts[k].tolist(),
                        "street_height_m": float(a["street_z"].flat[targets[k]]),
                        "transit": transit,
                    }
                )
    a["reserve_land"] = free & (cell_id > 0) & (plot_id == 0)
    return plots
