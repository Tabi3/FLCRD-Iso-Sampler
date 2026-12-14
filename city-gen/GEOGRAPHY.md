# Stage 1 · Coastal geography

This is the natural base for future settlement and transit planning. The geography entry point creates terrain, drainage, climate and movement layers. It leaves roads, grading, canal excavation, building placement and scenes to later stages. The earlier city generator still runs independently.

## Run

Use Linux with Python 3.11 or newer and g++ on PATH. The drainage kernel builds in a temporary directory on first use per process. The supplied maps used Python 3.12 on Linux. Install DejaVu Sans for the atlas typography.

```sh
python -m pip install -r requirements.txt
python geography_demo.py --out stage1 --seed 7 --benchmark --compare
python geography_demo.py --help
python -m unittest -v test_geography
python check_geography.py 24 > seeds.jsonl
```

For a faster preview add `--resolution-m 24`. The detail spacing defaults to one quarter of regional spacing. Use `--origin 1968 3984` to fix its southwest corner in metres. The automatic locator favors accessible shore, relief and a large river mouth. The comparison panel always uses the reference seeds 7, 42, 73 and 119 at 24 m. The seed sweep runs physical and drainage checks at the requested spacing. Use 6 for full resolution. A different regional resolution can change erosion and drainage. Sample windows from one region when you need continuity.

```python
from citygen.geography import Geography, GeographyConfig

region = Geography.generate(GeographyConfig(seed=7, latitude=14, wind_direction=45))
tile = region.window(1968, 3984)
height_m = tile.layers["elevation"]
land = region.graph("land")
cost, path = land.path(int(land.main[0]), int(land.main[-1]))
region.export("out/region")
tile.export("out/detail")
```

## Reading the data

Both default grids contain 2048 × 2048 samples. The region spans 12,288 m at 6 m spacing. Its 3,072 m window uses 1.5 m spacing. The local frame has east and north in metres and mean sea level at zero. Row zero is north. For southwest origin (x,y), spacing r and width L, the center of row i, column j is (x + (j + 0.5)r, y + L − (i + 0.5)r).

- Load `layers.npz` with NumPy. Use `metadata.json` for the affine transform, parameter values, class names, units and PNG decoding. For continuous PNGs multiply by png_scale and add png_offset. Masks are one-bit. Use NPZ for signed regional IDs.
- `geography.geojson` contains generalized water and preservation boundaries and stream reaches in local metric coordinates. Assign a local frame before GIS import. These coordinates have no geographic datum.
- `original`, `elevation` and `conditioned` hold initial, eroded and hydrologically filled elevations. The D8 receiver array stores a downstream flat regional index per cell, with −1 at sea. Follow it in the regional array even for detail pixels. The detail layer parent_node gives the corresponding regional cell. Catchment counts upstream contributing pixels including the current land cell.
- The window interpolates continuous fields, inherits regional categories and hydrology, adds small world-aligned relief on eligible land and redraws stream widths. It preserves upstream context across tiles. Slope and climate remain regional estimates.
- Read `land_graph.npz` and `marine_graph.npz` with scipy.sparse.load_npz. Validity masks and graphs.json identify usable nodes. At default settings nodes are 48 m block centers. Diagonals require both side blocks to be usable. Land costs penalize slopes, height changes and river crossings. Marine blocks must be fully inside the ocean-connected 15 m depth mask.
- `bottlenecks` estimates mean electrical current through the largest connected terrain component for 32 sampled pairs at 192 m spacing. Accessibility uses 12 anchors. Redundancy reports local degree. The route benchmark measures cached graph queries with path reconstruction. Batch throughput measures distance queries only.

## Planning assumptions

The generator tests seeded coastal alternatives for basin area, entrance width, shelter and deep access. Failure raises an error after the configured attempt limit. Preserve the natural harbor and its buffer when planning later earthworks. Canal suitability is a screening layer. Priority-Flood resolves closed depressions, then D8 routing accumulates rainfall and assigns Strahler order. Runoff assumes all rainfall drains downstream. Flood susceptibility, erosion, solar exposure and wind shelter are relative game-layout indicators.

Wind direction is the wet-season bearing from north in degrees. The dry season reverses by default. Wind vectors point downwind. The recommended ventilation axis is counterclockwise from east modulo 180°, snapped to 15°. The movement estimates describe potential corridors across natural terrain. Actual passenger demand, travel times, network capacity and constructed transit require later stages.
