"""Raster I/O, physical cell areas, and spatial output metadata."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import CRS, Transformer
import rasterio

from .sampling import sample_patches


def _cell_areas(dataset) -> float | np.ndarray:
    """Return square meters per cell (scalar or rows x 1)."""
    if dataset.crs is None:
        raise ValueError("Input raster needs a CRS to measure forest area")
    crs = CRS.from_user_input(dataset.crs)
    affine = dataset.transform
    determinant = abs(affine.a * affine.e - affine.b * affine.d)
    if determinant == 0 or not np.isfinite(determinant):
        raise ValueError("Input raster has a degenerate or nonfinite transform")
    if crs.is_projected:
        factors = [axis.unit_conversion_factor for axis in crs.axis_info[:2]]
        if len(factors) != 2 or any(v is None or not np.isfinite(v) or v <= 0 for v in factors):
            raise ValueError("Cannot convert projected CRS units to meters")
        return float(determinant * factors[0] * factors[1])
    if not crs.is_geographic:
        raise ValueError("Input must use a projected or geographic CRS")
    if affine.b != 0 or affine.d != 0:
        raise ValueError("Rotated geographic rasters must be reprojected to an equal-area CRS first")
    if any(not np.isclose(axis.unit_conversion_factor, np.pi / 180) for axis in crs.axis_info[:2]):
        raise ValueError("Geographic rasters must use angular units of degrees")
    if abs(affine.a) >= 180:
        raise ValueError("Geographic pixels must span less than 180 degrees of longitude")
    latitudes = affine.f + np.arange(dataset.height + 1) * affine.e
    if not np.all(np.isfinite(latitudes)) or np.any(np.abs(latitudes) > 90):
        raise ValueError("Geographic raster latitude boundaries must lie within [-90, 90]")
    # All cells in a north-up geographic row have the same geodesic area.
    geod = crs.get_geod()
    lon0, lon1 = affine.c, affine.c + affine.a
    areas = np.empty((dataset.height, 1), dtype=float)
    for row, (lat0, lat1) in enumerate(zip(latitudes[:-1], latitudes[1:])):
        area, _ = geod.polygon_area_perimeter(
            [lon0, lon1, lon1, lon0], [lat0, lat0, lat1, lat1]
        )
        areas[row, 0] = abs(area)
    return areas


def sample_raster(
    input_path: str | Path,
    output_path: str | Path,
    n: int,
    percentage: float,
    *,
    seed: int | None = None,
    forest_values: tuple[float, ...] = (1,),
    band: int = 1,
    connectivity: int = 4,
    overwrite: bool = False,
) -> dict:
    """Sample a forest raster and write labels, seed GeoJSON, and a summary.

    Forest defaults to value 1. The percentage denominator is exclusively
    eligible forest area. Nonforest, masked, and nonfinite pixels are excluded.
    Outputs are staged before publishing, so failed sampling writes no outputs.
    """
    source, output = Path(input_path), Path(output_path)
    if output.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("Output must have a .tif or .tiff extension")
    seed_path = output.with_suffix(".seeds.geojson")
    summary_path = output.with_suffix(".summary.json")
    destinations = [output, seed_path, summary_path]
    if any(p.resolve() == source.resolve() for p in destinations):
        raise ValueError("Output paths must differ from the input raster")
    for path in destinations:
        if path.exists() and os.path.samefile(path, source):
            raise ValueError("Output paths must not refer to the input raster")
        if path.exists() and not overwrite:
            raise FileExistsError(f"Output exists: {path}; use --overwrite to replace outputs")
    values = np.asarray(forest_values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("forest_values must contain finite numeric class values")
    with rasterio.open(source) as dataset:
        if isinstance(band, bool) or not isinstance(band, int) or not 1 <= band <= dataset.count:
            raise ValueError(f"band must be between 1 and {dataset.count}")
        data = dataset.read(band, masked=True)
        eligible = ~np.ma.getmaskarray(data) & np.isfinite(data.data) & np.isin(data.data, values)
        if not np.any(eligible):
            raise ValueError(f"No eligible forest cells found for values {values.tolist()}")
        areas = _cell_areas(dataset)
        result = sample_patches(
            eligible, n, percentage, seed=seed, connectivity=connectivity, pixel_area=areas
        )
        transform, crs = dataset.transform, dataset.crs
        height, width = dataset.shape

    to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    features = []
    for patch, (row, col) in enumerate(result.seeds, start=1):
        x, y = rasterio.transform.xy(transform, int(row), int(col), offset="center")
        lon, lat = to_wgs84.transform(x, y, errcheck=True)
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {
                "patch_id": patch, "row": int(row), "column": int(col),
                "source_x": x, "source_y": y,
                "pixel_count": int(result.pixel_counts[patch - 1]),
                "area_m2": float(result.patch_areas[patch - 1]),
            },
        })
    summary = {
        "input": str(source.resolve()), "output": str(output.resolve()),
        "seeds_file": str(seed_path.resolve()), "summary_file": str(summary_path.resolve()),
        "band": band, "forest_values": values.tolist(), "seed": seed,
        "patch_count": n, "connectivity": connectivity,
        "requested_percentage": percentage, "actual_percentage": result.actual_percentage,
        "forest_pixel_count": int(np.count_nonzero(eligible)),
        "sampled_pixel_count": int(result.pixel_counts.sum()),
        "forest_area_m2": result.eligible_area, "target_area_m2": result.target_area,
        "sampled_area_m2": result.sampled_area,
        "overshoot_area_m2": max(0.0, result.sampled_area - result.target_area),
        "area_method": "geodesic" if crs.is_geographic else "projected",
        "crs": crs.to_string(),
        "patches": [f["properties"] for f in features],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".flcrd-", dir=output.parent) as staging:
        staged = [Path(staging) / path.name for path in destinations]
        # Build a fresh profile: input compression, palettes, and nodata may
        # be incompatible with uint32 patch IDs.
        with rasterio.open(
            staged[0], "w", driver="GTiff", height=height, width=width,
            count=1, dtype="uint32", crs=crs, transform=transform,
            nodata=0, compress="deflate", BIGTIFF="IF_SAFER",
        ) as target:
            target.write(result.labels, 1)
            target.set_band_description(1, "Patch ID (0 = outside sampled patches)")
            target.update_tags(
                requested_percentage=str(percentage), actual_percentage=str(result.actual_percentage),
                random_seed=str(seed), forest_values=json.dumps(values.tolist()),
            )
        staged[1].write_text(json.dumps({"type": "FeatureCollection", "features": features}, indent=2, allow_nan=False) + "\n")
        staged[2].write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        published = []
        try:
            for temporary, destination in zip(staged, destinations):
                if overwrite:
                    os.replace(temporary, destination)
                else:
                    # Exclusive creation protects existing outputs even if a
                    # second process creates a destination after our preflight.
                    os.link(temporary, destination)
                published.append(destination)
        except OSError:
            if not overwrite:
                for path in published:
                    path.unlink()
            raise
    return summary
