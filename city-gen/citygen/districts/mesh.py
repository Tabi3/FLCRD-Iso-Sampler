"""Face-local quad meshes. Roads are reconciled at shared edges after fitting."""

import math
from types import SimpleNamespace

import numpy as np
import shapely as sh
from scipy import ndimage as nd
from shapely import MultiPoint, Point, Polygon
from shapely.affinity import affine_transform

from ..infrastructure.layout import index
from ..topology import cells
from .quality import plot_shapes

PITCH = {
    "core": 204,
    "business": 234,
    "mixed": 216,
    "dense": 225,
    "residential": 288,
    "hillside": 192,
    "research": 330,
    "civic": 324,
    "industry": 432,
    "logistics": 480,
    "recreation": 456,
    "periphery": 360,
}
TYPES = list(PITCH)


def shapes(ids, step=6):
    """Polygonize shared raster edges once, preserving nested holes exactly."""
    n = len(ids)
    segments = []
    v = np.pad(ids, 1)
    for axis in (0, 1):
        i, j = np.nonzero(np.diff(v, axis=axis))
        x = (j - 1 + axis) * step
        y = (n - i + axis) * step
        segments.append(
            np.stack(
                [
                    np.column_stack((x, y)),
                    np.column_stack((x + step * (1 - axis), y - step * axis)),
                ],
                axis=1,
            )
        )
    result = {}
    for p in sh.get_parts(sh.polygonize(sh.linestrings(np.concatenate(segments)))):
        k = int(ids[index(np.array(p.representative_point().coords[0]), n, step)])
        if k:
            result.setdefault(k, []).append(p.simplify(0))
    return {k: sh.union_all(v) if len(v) > 1 else v[0] for k, v in result.items()}


def parts(shape, kind=Polygon):
    if isinstance(shape, kind):
        if not shape.is_empty:
            yield shape
    elif hasattr(shape, "geoms"):
        for piece in shape.geoms:
            yield from parts(piece, kind)


def field(a, p, c):
    # Average fourth harmonics so orthogonal streets share one orientation.
    n = len(p["urban"])

    def reduce(v):
        return v.reshape(n, 4, n, 4).mean((1, 3))

    theta = np.deg2rad(a["contour_axis"] * 4)
    terrain = reduce(np.cos(theta)) + 1j * reduce(np.sin(theta))
    weight = np.minimum(1, reduce(a["natural_slope"]) / 12)
    wind = np.exp(4j * np.deg2rad(p["axis"]))
    main = nd.gaussian_filter(a["barrier"].astype("f")[::4, ::4], 3)
    sy, sx = np.gradient(main)
    axis = np.exp(4j * np.arctan2(sx, sy))
    # Tide and shore edges can bend grids near a waterfront.
    dy, dx = np.gradient(nd.gaussian_filter(a["water"][::4, ::4].astype("f"), 6))
    water = np.exp(4j * np.arctan2(dx, dy))
    direction = (
        terrain * weight * (1 + c.natural_terrain_bias)
        + wind * c.wind_alignment
        + axis * np.clip(40 * np.hypot(sx, sy), 0, 1)
        + water * np.clip(30 * np.hypot(dx, dy), 0, 1)
        + 0.15 * c.modularity
    )
    return nd.gaussian_filter(direction, 7)


def classify(p, y, x, slope):
    score = p["intensity"][y, x]
    if slope > 11:
        return "hillside"
    if score > 0.82 and p["central"][y, x]:
        return "core"
    if p["logistics"][y, x] > 0.85 * p["residential"][y, x]:
        return "logistics" if score > 0.4 else "industry"
    if (
        p["research"][y, x] > 0.93 * p["residential"][y, x]
        and score > 0.38
        and p["business"][y, x] < 1.2 * p["residential"][y, x]
    ):
        return "research"
    if p["civic"][y, x] > 0.88 * p["residential"][y, x] and score > 0.41:
        return "civic"
    if p["leisure"][y, x] > 1.06 * p["residential"][y, x]:
        return "recreation"
    if p["business"][y, x] > 1.15 * p["residential"][y, x]:
        return "business"
    if score > 0.6:
        return "dense"
    if score > 0.42:
        return "mixed"
    if score < 0.24:
        return "periphery"
    return "residential"


def districts(m, a, c):
    p = m.plan.layers
    n = len(a["urban"])
    direction = field(a, p, c)
    if c.layout == "graph":
        bearing = (np.rint(np.degrees(np.angle(direction)) / 60) * 15) % 90
        a["field_axis"] = bearing.astype("B").repeat(4, 0).repeat(4, 1)
    a["orientation"] = np.zeros((n, n), "B")
    a["district"] = np.zeros((n, n), "i")
    # No district division from an overhead or a buried alignment alone.
    safe = a["urban"] & ~(
        a["water"]
        | a["protected"]
        | a["barrier"]
        | m.layers["supports"]
        | m.layers["portals"]
    )
    safe &= ~(m.layers["surface"] & m.layers.get("tram", False))
    inside = nd.distance_transform_edt(safe) > 3.5
    inside = nd.binary_opening(inside, iterations=4)
    lab, _count = nd.label(inside)
    keep = np.bincount(lab.ravel()) >= 500
    keep[0] = False
    outlines = shapes(lab * keep[lab])
    rng = np.random.default_rng([c.seed, 416])
    intens = p["intensity"]
    result = []
    for _, poly in sorted(outlines.items()):
        # Round the raster stair steps inward, leaving room for frontage.
        face = (
            poly.simplify(5)
            .buffer(-35, quad_segs=3)
            .buffer(35, quad_segs=3)
            .simplify(8)
        )
        for division in parts(face):
            if division.area < 20000:
                continue
            x0, y0, x1, y1 = division.bounds
            pitch = 1040
            xv = np.arange(x0 + pitch * 0.35, x1, pitch)
            yv = np.arange(y0 + pitch * 0.35, y1, pitch)
            X, Y = np.meshgrid(xv, yv)
            candidates = np.column_stack([X.ravel(), Y.ravel()])
            candidates += rng.uniform(-160, 160, candidates.shape)
            sites = [pt for pt in candidates if division.contains(Point(pt))]
            if len(sites) < 2:
                zones = [division]
            else:
                diagram = sh.voronoi_polygons(
                    MultiPoint(sites), extend_to=division.envelope
                )
                zones = [
                    q for f in diagram.geoms for q in parts(f.intersection(division))
                ]
                # Absorb small scraps instead of attaching a separate grid.
                for q in sorted(zones.copy(), key=lambda v: v.area):
                    if q.area >= 180000 or q not in zones or len(zones) == 1:
                        continue
                    near = max(
                        (r for r in zones if r != q),
                        key=lambda v: v.intersection(q).length,
                    )
                    if near.intersection(q).length > 1:
                        merged = q.union(near)
                        if merged.geom_type == "Polygon":
                            zones.remove(q)
                            zones.remove(near)
                            zones.append(merged)
            for zone in zones:
                if zone.area < 12000:
                    continue
                zone = sh.set_precision(zone, 0.1)
                for face in parts(zone):
                    center = np.array(face.representative_point().coords[0])
                    y, x = index(center, len(p["urban"]), 24)
                    i, j = index(center, n, 6)
                    sl = np.s_[max(0, i - 32) : i + 32, max(0, j - 32) : j + 32]
                    kind = classify(p, y, x, float(a["natural_slope"][sl].mean()))
                    phi = direction[
                        max(y - 10, 0) : y + 10, max(x - 10, 0) : x + 10
                    ].mean()
                    angle = (
                        int(
                            round(np.degrees(np.angle(phi)) / 4 / c.orientation_step)
                            * c.orientation_step
                        )
                        % 90
                    )
                    spacing = (
                        PITCH[kind]
                        / c.arterial_density
                        * (1 - 0.14 * c.transit_priority * p["transit_access"][y, x])
                    )
                    key = len(result) + 1
                    result.append(
                        {
                            "id": key,
                            "geometry": face,
                            "kind": kind,
                            "angle": angle,
                            "pitch": float(spacing),
                            "intensity": float(intens[y, x]),
                        }
                    )
                    xmin, ymin, xmax, ymax = face.bounds
                    iy, ix = np.ogrid[
                        max(0, int(n - ymax / 6)) : min(n, int(n - ymin / 6) + 1),
                        max(0, int(xmin / 6)) : min(n, int(xmax / 6) + 1),
                    ]
                    ii, jj = np.nonzero(
                        sh.contains_xy(face, (ix + 0.5) * 6, (n - iy - 0.5) * 6)
                    )
                    ids = (iy[ii, 0], ix[0, jj])
                    a["district"][ids] = key
                    a["orientation"][ids] = angle
    return result


def grid_shift(face, cx, cy, dx, dy, pitch, m):
    """Estimate usable full blocks at 25 translations in the local grid."""
    local = affine_transform(
        face, [dx, dy, -dy, dx, -dx * cx - dy * cy, dy * cx - dx * cy]
    )
    sample = pitch / 15
    xmin, ymin, xmax, ymax = local.bounds
    x, y = np.meshgrid(
        np.arange(xmin + sample / 2, xmax, sample),
        np.arange(ymin + sample / 2, ymax, sample),
    )
    inside = sh.contains_xy(local, x, y)
    u = x[inside] / pitch + m / 2
    v = y[inside] / pitch + m / 2
    best = -np.inf
    result = (0, 0)
    for a in (0, -0.2, 0.2, -0.4, 0.4):
        for b in (0, -0.2, 0.2, -0.4, 0.4):
            bins = (u - a).astype(int) + m * (v - b).astype(int)
            f = np.bincount(bins) / 225
            # Reward area in complete squares and penalize thin peripheral slices.
            score = np.sum(f**2 - 0.08 * ((f > 0) & (f < 0.38)))
            if score > best:
                best = score
                result = (pitch * (a * dx - b * dy), pitch * (a * dy + b * dx))
    return result


def wedge(g):
    # Test the convex outline to ignore incidental vertices on clipped edges.
    hull = g.convex_hull.simplify(0.09 * np.sqrt(g.area))
    return (
        len(hull.exterior.coords) == 4
        or g.area < 0.58 * g.minimum_rotated_rectangle.area
    )


def fit(zone, c):
    """Compare actual clipped cell shapes, before laying out any plots."""
    pitch = zone["pitch"]

    def objective(tiles):
        area, aspect, fill, square = plot_shapes([q["geometry"] for q in tiles])
        # Prefer regular quad coverage while keeping each district's module.
        quads = np.array([q["quad"] for q in tiles])
        variation = np.abs(np.log(area / pitch**2))
        return float(
            np.average(
                1.5 * square + fill + aspect + 0.35 * quads - 0.42 * variation,
                weights=area,
            )
        )

    # Keep Voronoi patches and poles in the mesh when comparing spacings.
    options = [
        fit_pitch(zone, c, pitch * scale) for scale in (1, 0.92, 1.08, 0.84, 1.16)
    ]
    return max(options, key=objective)


def fit_pitch(zone, c, size):
    face = zone["geometry"]
    cx, cy = face.centroid.coords[0]
    phi = math.radians(zone["angle"])
    dx, dy = math.cos(phi), math.sin(phi)
    m = max(
        3,
        math.ceil(
            2 * max(math.hypot(x - cx, y - cy) for x, y in face.exterior.coords) / size
        )
        + 1,
    )
    extent = m * size
    if c.layout != "voronoi":
        sx, sy = grid_shift(face, cx, cy, dx, dy, size, m)
        cx += sx
        cy += sy
    transform = [
        dx,
        -dy,
        dy,
        dx,
        cx - (dx - dy) * extent / 2,
        cy - (dx + dy) * extent / 2,
    ]
    layout = c.layout
    if layout == "hybrid" and (
        zone["id"] % 5 >= round(5 * (1 - c.quad_preference) * 2)
        or face.area < 5 * size**2
    ):
        layout = "quad"
    settings = SimpleNamespace(
        cells=m,
        size_m=extent,
        layout=layout,
        seed=c.seed + zone["id"] * 173,
        distortion=0
        if layout == "quad" and c.modularity >= 0.8
        else 0.18 * (1 - c.modularity),
        poles=round(c.pole_density * m * m / 3),
    )
    records = []
    for polygon, kind in cells(settings):
        shape = affine_transform(polygon, transform)
        interior = face.covers(shape)
        for tile in parts(shape.intersection(face)):
            if tile.area > 1:
                records.append(
                    {
                        "geometry": tile,
                        "district": zone["id"],
                        "kind": kind,
                        "interior": interior,
                        "quad": len(tile.exterior.coords) == 5,
                    }
                )
    return merge_fragments(records, size)


def merge_fragments(records, size):
    # Merge slivers and wedges where the new block is compact.
    for cell in sorted(records.copy(), key=lambda t: t["geometry"].area):
        g = cell["geometry"]
        small = g.area <= min(size**2 * 0.18, 9500)
        if cell not in records or (
            not small and (g.area > 0.85 * size**2 or not wedge(g))
        ):
            continue
        adjacent = [
            (g.intersection(v["geometry"]).length, v)
            for v in records
            if v is not cell and g.intersects(v["geometry"])
        ]
        if adjacent:

            def rank(item, g=g):
                length, neighbor = item
                other = neighbor["geometry"]
                rect = g.union(other).minimum_rotated_rectangle
                return (
                    (g.area + other.area) / rect.area
                    + 0.45 * length / size
                    - 0.3 * abs((g.area + other.area) / size**2 - 1)
                    if length > 2
                    else -1e6
                )

            length, v = max(adjacent, key=rank)
            if length > 2:
                merged = g.union(v["geometry"])
                if merged.geom_type == "Polygon" and (
                    small
                    or (
                        merged.area < 1.7 * size**2
                        and merged.area > 0.62 * merged.minimum_rotated_rectangle.area
                    )
                ):
                    records.remove(cell)
                    v.update(geometry=merged, interior=False, quad=False)
    return records
