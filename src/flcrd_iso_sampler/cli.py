"""Command-line interface for FLCRD patch sampling."""

import argparse
import sys

from pyproj.exceptions import ProjError
from rasterio.errors import RasterioError

from .raster import sample_raster


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Grow n random connected patches to a percentage of forest area (forest = 1)."
    )
    parser.add_argument("input", help="Georeferenced forest land cover raster")
    parser.add_argument("output", help="Output patch ID GeoTIFF (.tif)")
    parser.add_argument("-n", "--locations", type=int, required=True, help="Number of distinct random seeds")
    parser.add_argument("-p", "--percentage", type=float, required=True, help="Percentage of forest area, in (0, 100]")
    parser.add_argument("--seed", type=int, help="Nonnegative random seed for reproducibility")
    parser.add_argument("--forest-values", type=float, nargs="+", default=[1], help="Forest class values (default: 1)")
    parser.add_argument("--band", type=int, default=1, help="Input band (default: 1)")
    parser.add_argument("--connectivity", type=int, choices=[4, 8], default=4, help="Shared edge (4) or edge/corner (8) growth")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files")
    args = parser.parse_args(argv)
    try:
        summary = sample_raster(
            args.input, args.output, args.locations, args.percentage, seed=args.seed,
            forest_values=tuple(args.forest_values), band=args.band,
            connectivity=args.connectivity, overwrite=args.overwrite,
        )
    except (ValueError, OSError, RasterioError, ProjError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(
        f"Sampled {summary['sampled_pixel_count']} forest cells in {summary['patch_count']} patches: "
        f"{summary['actual_percentage']:.6g}% of forest area "
        f"(target {summary['requested_percentage']:g}%)."
    )
    print(f"Patches: {summary['output']}")
    print(f"Seeds:   {summary['seeds_file']}")
    print(f"Summary: {summary['summary_file']}")
    return 0
