# Forest Land Cover Random Patch Sampler

Select **n random forest cells** and grow them into connected patches whose
combined area reaches a requested percentage of the forest land cover area.
By default, **value `1` means forest**. Other values, NoData, raster-masked
cells, and nonfinite values are excluded from sampling, growth, and the area
denominator. No forest classification step is required.

## Install

Requires Python 3.10 or newer. Rasterio and pyproj wheels include their native
geospatial libraries on commonly supported platforms.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

The prepared cloud environment uses `/workspace/.venvs/flcrd-iso-sampler`;
activate it with `source /workspace/.venvs/flcrd-iso-sampler/bin/activate`.

## Sample a raster

For example, choose 10 seed locations and grow patches to cover 20% of the
forest area:

```bash
flcrd-sample forest.tif outputs/patches.tif \
  --locations 10 --percentage 20 --seed 42
```

`python -m flcrd_iso_sampler` provides the same CLI. Use `--help` for all options.
The input must be a georeferenced raster readable by Rasterio. It is never modified.

Outputs:

| File | Contents |
| --- | --- |
| `patches.tif` | One `uint32` band: patch IDs `1..n`; `0` is background/NoData. Input grid and CRS are preserved. |
| `patches.seeds.geojson` | Seed cell centers as WGS84 points, with patch ID, zero-based row/column, source coordinates, pixel count, and patch area in square meters. |
| `patches.summary.json` | Forest area, requested and achieved coverage, area overshoot, random seed, CRS, and per-patch statistics. |

Existing outputs are protected unless `--overwrite` is supplied. Use
`--forest-values 1 2` for an alternate classification, `--band 2` for another
band, or `--connectivity 8` to permit diagonal growth (default: 4, shared edges).

## Python API

```python
from flcrd_iso_sampler import sample_raster

summary = sample_raster(
    "forest.tif",
    "outputs/patches.tif",
    n=10,
    percentage=20,
    seed=42,
)
print(summary["actual_percentage"])
```

For an in-memory binary forest mask:

```python
import numpy as np
from flcrd_iso_sampler import sample_patches

forest = np.ones((100, 100), dtype=bool)
result = sample_patches(forest, n=10, percentage=20, seed=42, pixel_area=900)
labels = result.labels  # 30 m × 30 m cells, area in m²
```

## How sampling and growth work

1. Choose `n` distinct eligible cells uniformly without replacement.
2. Label the seeds `1..n`. Collect their eligible, unsampled neighbors into a frontier.
3. Repeatedly choose a frontier cell uniformly at random and assign it to a
   randomly chosen adjacent patch. Add its eligible neighbors to the frontier.
4. Stop when the combined sampled area reaches the target.

Every patch contains its seed and stays connected under the selected neighbor
rule. Patches have variable sizes; there is no equal-size or compact-shape
constraint. Labels never overlap, but different patches **can touch**. A binary
union can therefore contain fewer than `n` connected components. This tool does
not enforce a buffer between patches.

The target is `percentage / 100 × eligible forest area`. Whole pixels impose
area granularity: achieved area reaches the target and can exceed it by less
than one final cell's area, subject to floating-point tolerance. If the initial
`n` seed cells already exceed the target, the request fails with an explanation.

For projected rasters, area is the affine cell area converted to square meters.
Use a suitable **equal-area projected CRS** when physical area accuracy is
important; other projections retain their map-area distortion. For north-up
geographic rasters, each row's cell area is calculated on the CRS ellipsoid with
pyproj, accounting for latitude. Rotated geographic grids must be reprojected
first. Seed selection is uniform by cell, not weighted by physical area.

Disconnected forest may make the target unreachable from the chosen seeds.
The tool reports the reachable percentage and writes no output for that failed
sample. Try more locations, a different `--seed`, 8-connectivity, or a smaller
percentage. A fixed seed reproduces a sample with the same input, parameters,
and dependency versions.

The current implementation loads the raster band and maintains masks and a
frontier in memory. It is intended for rasters that fit comfortably in RAM;
it is not an out-of-core sampler. Runtime scales with raster size plus sampled
cells and does not require a database, GPU, credentials, or web service.

## Development and checks

```bash
python -m pytest
python -m build
```

Tests use synthetic projected and geographic rasters and check connectivity,
coverage, forest/NoData exclusion, reproducibility, georeferencing, spatial
outputs, command-line execution, and failure handling. Generated raster outputs
can be kept in the ignored `outputs/` directory.
