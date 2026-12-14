"""Measure realized block geometry, lot coverage and street bearings in metres."""

import numpy as np
import shapely as sh


def plot_shapes(polygons):
    parcels = np.asarray(polygons, dtype=object)
    area = sh.area(parcels)
    rect = sh.oriented_envelope(parcels)
    corners = sh.get_coordinates(rect).reshape(-1, 5, 2)
    sides = np.linalg.norm(np.diff(corners, axis=1), axis=2)
    aspect = sides.min(axis=1) / sides.max(axis=1)
    fill = area / sh.area(rect)
    square = (fill >= 0.8) & (aspect >= 0.75)

    return area, aspect, fill, square


def cell_quality(cells, layers=None):
    area, aspect, fill, square = plot_shapes(cells)
    if layers is not None:
        layers["square_cell"] = np.r_[False, square][layers["cell_id"]]
    return {
        "square_cell_area_km2": float(area[square].sum() * 1e-6),
        "square_cell_area_share": float(area[square].sum() / area.sum()),
        "cell_rectangularity": float(np.average(fill, weights=area)),
        "cell_short_to_long": float(np.average(aspect, weights=area)),
    }


def quality(polygons, lines, layers=None):
    area, aspect, fill, square = plot_shapes(polygons)
    rectangle = (fill >= 0.8) & (aspect >= 1 / 2.5) & (aspect <= 1 / 1.35)
    if layers is not None:
        layers["rectangular_plot"] = np.r_[False, rectangle][layers["plot_id"]]
        layers["near_square"] = np.r_[False, square][layers["plot_id"]]

    def weighted(v):
        return float(np.average(v, weights=area)) if len(area) else 0.0

    lines = np.asarray(lines, dtype=object)
    blocks = sh.get_parts(sh.polygonize(lines))
    blocks = blocks[sh.area(blocks) > 400]
    simple = sh.simplify(blocks, np.sqrt(sh.area(blocks)) * 0.085)
    triangles = sh.get_num_points(sh.get_exterior_ring(simple)) == 4
    xy, idx = sh.get_coordinates(lines, return_index=True)
    v = np.diff(xy, axis=0)[np.diff(idx) == 0]
    length = np.linalg.norm(v, axis=1)
    err = abs((np.degrees(np.arctan2(v[:, 1], v[:, 0])) + 7.5) % 15 - 7.5)
    # Adjacent collinear samples form a straight run. Curves are measured
    # separately through the all-samples metric below.
    bearing = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    edge_id = idx[:-1][np.diff(idx) == 0]
    starts = np.r_[
        0, 1 + np.flatnonzero((abs(np.diff(bearing)) > 0.001) | (np.diff(edge_id) != 0))
    ]
    runs = np.add.reduceat(length, starts)
    straight = runs >= 20
    return {
        "straight_km": float(runs[straight].sum() / 1000),
        "off_axis_straight_runs": int((straight & (err[starts] > 0.01)).sum()),
        "straight_runs": int(straight.sum()),
        "rectangular_plot_area_km2": float(area[rectangle].sum() * 1e-6),
        "median_plot_aspect": float(np.median(1 / aspect)) if len(area) else 0.0,
        "plot_area_km2": float(area.sum() * 1e-6),
        "square_area_km2": float(area[square].sum() * 1e-6),
        "square_area_share": weighted(square),
        "rectangularity": weighted(fill),
        "short_to_long": weighted(aspect),
        "street_blocks": len(blocks),
        "triangular_blocks": int(triangles.sum()),
        "bearing_15_share": float(length[err < 0.01].sum() / max(1, length.sum())),
    }
