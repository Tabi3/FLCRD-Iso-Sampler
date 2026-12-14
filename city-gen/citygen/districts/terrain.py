"""Plot benches with planar falls and explicit retaining boundaries."""

import numpy as np
from scipy import ndimage as nd

from citygen.infrastructure.earth import enlarge


def edges(ids, z, threshold=1.5):
    mask = np.zeros_like(ids, bool)
    for axis in (0, 1):
        q = np.diff(ids, axis=axis) != 0
        q &= abs(np.diff(z, axis=axis)) >= threshold
        if axis:
            mask[:, 1:] |= q
        else:
            mask[1:] |= q
    return mask


def analysis(m):
    a = m.layers
    p = m.plan.layers
    g = m.plan.geography.layers
    step = m.step
    if step != 6:
        raise ValueError("Stage 4 uses the 6 m regional grid")
    if "settlement" not in p:
        raise ValueError(
            "Use load_infrastructure with all three stages or generate the complete pipeline"
        )
    original = g["elevation"]
    z = a["elevation"]
    urban = enlarge(p["urban"], 4)
    natural = nd.gaussian_filter(original, 5)
    dy, dx = np.gradient(natural, step)
    slope = np.hypot(dy, dx)
    relief = natural - nd.gaussian_filter(natural, 23)
    water = g["ocean"] | g["river"] | g["lake"] | a["river"] | a["lake"] | a["canal"]
    reserve = (
        enlarge(p["protected"] | p["margin"] | p["park"] | p["ventilation_corridor"], 4)
        | g["preserve"]
        | g["wetland"]
    )
    barrier = a["surface"] & (
        a.get("rail", False) | a.get("highway", False) | a.get("metro", False)
    )
    fixed = (
        water
        | reserve
        | nd.binary_dilation(
            a["surface"] | a["supports"] | a["stations"] | a["portals"] | a["culvert"],
            iterations=2,
        )
    )
    # Keep cover over shallow tunnels and headroom below low viaducts.
    for mode in ("highway", "rail", "metro", "tram", "active"):
        if mode in a:
            fixed |= a[mode] & (abs(a[mode + "_z"] - z) < 22)
    divisions, _ = nd.label(urban & ~(water | reserve | nd.binary_dilation(barrier)))
    landform = np.select(
        [
            water,
            slope > 0.48,
            (abs(relief) < 3) & (slope < 0.055),
            relief > 10,
            relief < -8,
            (slope < 0.095) & (abs(relief) < 7),
        ],
        [0, 5, 1, 3, 4, 6],
        2,
    ).astype("B")
    return {
        "original": original,
        "infrastructure": z,
        "regional_target": enlarge(p["grade_target"], 4),
        "natural_form": landform,
        "contour_axis": (np.degrees(np.arctan2(dx, dy)) % 180).astype("f"),
        "natural_slope": np.degrees(np.arctan(slope)),
        "fixed": fixed,
        "urban": urban,
        "water": water,
        "canal": a["canal"],
        "canal_bridge": a["canal"] & a["bridge"],
        "canal_tunnel": a["canal"] & a["tunnel"],
        "protected": reserve,
        "division": divisions,
        "barrier": barrier,
    }


def redirect(final, level, groups, key, sl, grade):
    """Test four perpendicular falls against the surrounding spill heights."""
    from ..geography.hydrology import route

    y, x = np.nonzero(groups[sl] == key)
    y += sl[0].start
    x += sl[1].start
    xy = np.column_stack((x - x.mean(), y.mean() - y)) * 6
    n = max(np.ptp(y), np.ptp(x)) + 5
    ij = y - y.min() + 2, x - x.min() + 2
    patch = np.zeros((n, n), "f")
    patch[ij] = 1
    rim = nd.binary_dilation(patch > 0, np.ones((3, 3))) & (patch == 0)
    ry, rx = np.nonzero(rim)
    rows, cols = ry + y.min() - 2, rx + x.min() - 2
    valid = (rows >= 0) & (rows < len(final)) & (cols >= 0) & (cols < len(final))
    patch[ry[valid], rx[valid]] = level[rows[valid], cols[valid]]
    patch[ry[~valid], rx[~valid]] = final.max() + 100
    outlets = ~rim
    outlets[ij] = False
    base = final[y, x].mean(dtype=float)
    gx, gy = grade[key]
    best = np.inf
    for slope in [(gx, gy), (-gy, gx), (gy, -gx), (-gx, -gy)]:
        delta = xy @ slope
        patch[ij] = delta + max(base, 1 - delta.min())
        depth = (route(patch, outlets)[0][ij] - patch[ij]).max()
        if depth < best:
            best = depth
            grade[key] = slope
            final[y, x] = patch[ij]
        if best <= 0.10:
            break


def terraces(a, c, plots, ocean=None):
    """Share a downhill plane across each connected group of lots."""
    from ..geography.hydrology import route

    z = a["infrastructure"]
    ids = a["plot_id"]
    labels = ids if c.terrace_intensity else np.zeros_like(ids)
    groups, count = nd.label(labels > 0)
    a["grading_group"] = groups
    bench = z.copy()
    final = a["elevation"].copy()
    grade = np.zeros((count + 1, 2))
    tiers = np.zeros(len(plots) + 1, "i")
    orientation = a.get("orientation", np.zeros_like(ids, dtype="B"))
    street = np.array([0] + [p["street_height_m"] for p in plots])
    slices = nd.find_objects(groups)
    for key, sl in enumerate(slices, 1):
        mask = groups[sl] == key
        y, x = np.nonzero(mask)
        lots = ids[sl][mask]
        keys, local = np.unique(lots, return_inverse=True)
        xy = np.column_stack((x - x.mean(), y.mean() - y)) * 6
        ground = z[sl][mask].astype(float)
        relief = ground + c.natural_terrain_bias * (a["original"][sl][mask] - ground)
        trend = np.linalg.lstsq(xy, relief - relief.mean(), rcond=None)[0]
        # Use only the two perpendicular grid axes of the dominant district.
        angle = np.radians(np.bincount(orientation[sl][mask]).argmax())
        u, v = np.cos(angle), np.sin(angle)
        axes = np.array([[u, v], [-v, u]])
        slopes = axes @ trend
        best = np.argmax(abs(slopes))
        axis = axes[best] * (-1 if slopes[best] < 0 else 1)
        grade[key] = axis * c.drainage_grade
        run = xy @ axis
        centers = np.bincount(local, weights=run) / np.bincount(local)
        # Quantize whole lots into rows. Keep near-flat land on one tread.
        rise = c.terrace_step * c.terrace_intensity
        if rise and abs(slopes[best]) > c.drainage_grade + rise / c.tread_run:
            tiers[keys] = np.clip(np.rint(centers / c.tread_run), -1, 1).astype(int)
        offsets = tiers[keys] * rise
        base = np.median(0.7 * ground + 0.3 * street[lots])
        plane = run * c.drainage_grade + offsets[local]
        bench[sl][mask] = plane + max(base, 1 - plane.min())
    active = labels > 0
    final[active] = bench[active]
    lift = np.zeros(count + 1)
    if count and ocean is not None:
        # Recheck spill heights after raising a shared pad, since the outlet
        # of one block may depend on a downstream block.
        for iteration in range(4):
            level = route(final, ocean)[0]
            depth = np.zeros(count + 1)
            np.maximum.at(depth, groups[active], level[active] - final[active])
            # A persistent depression inside a block can be trapped behind a
            # riser. Raising both sides repeatedly leaves its depth unchanged.
            if iteration == 1 and depth.max() > 0.10:
                for key in np.flatnonzero(depth > 0.10):
                    sl = slices[key - 1]
                    affected = np.unique(labels[sl][groups[sl] == key])
                    tiers[affected] = 0
                    redirect(final, level, groups, key, sl, grade)
                continue
            correction = np.where(depth > 0.10, depth + 0.05, 0)
            if not correction.any():
                break
            lift += correction
            final[active] += correction[groups[active]]
        bench[active] = final[active]
    records = []
    for plot, sl in zip(plots, nd.find_objects(labels)):
        mask = labels[sl] == plot["id"]
        y, x = np.nonzero(mask)
        east = (x + sl[1].start + 0.5) * 6
        north = (len(z) - y - sl[0].start - 0.5) * 6
        center = np.array([east.mean(), north.mean()])
        key = int(groups[sl][mask][0])
        gx, gy = grade[key]
        plane = bench[sl][mask]
        h = plane.mean(dtype=float)
        delta = plane - z[sl][mask]
        points = np.column_stack((east, north))
        records.append(
            dict(
                **plot,
                height_m=float(h),
                grading_group=key,
                tier=int(tiers[plot["id"]]),
                spill_raise_m=float(lift[key]),
                east_grade=float(gx),
                north_grade=float(gy),
                center=points[
                    np.linalg.norm(points - center, axis=1).argmin()
                ].tolist(),
                outlet=points[plane.argmin()].tolist(),
                cut_m3=float(np.maximum(-delta, 0).sum() * 36),
                fill_m3=float(np.maximum(delta, 0).sum() * 36),
            )
        )
    tread = np.where(active, tiers[labels] + 2, 0).astype("B")
    riser = np.zeros_like(active)
    for axis in (0, 1):
        y, x = np.nonzero(np.diff(tread.astype("i"), axis=axis) != 0)
        y2, x2 = y + 1 - axis, x + axis
        shared = active[y, x] & active[y2, x2]
        riser[y[shared], x[shared]] = True
    a.update(
        tread=tread,
        riser=riser,
        terraced=bench,
        terrace_id=labels,
        retaining=edges(labels, bench),
        elevation=final,
        cut=np.maximum(z - final, 0),
        fill=np.maximum(final - z, 0),
    )
    return records
