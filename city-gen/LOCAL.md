# Stage 5 · Local streets and walking alleys

Run from the city-gen directory with the same Python environment as Stage 4. For an existing compact Network-data.zip, only the last two commands are needed after installing dependencies.

```sh
python -m pip install -r requirements.txt
python district_demo.py --layout graph --seed 7 --compact --out stage4
python local_demo.py stage4 --out stage5
STAGE4=stage4 python -m unittest -v test_local
```

Replace both occurrences of the input directory in the last two commands with the path to Network-data.zip to reuse the seed 7 example. Stage 5 reads the exported PNGs, district features and graph. It leaves the source unchanged. Provide a new output directory for each variant.

## Controls

- `--seed` varies proposal ranking and vehicle direction restrictions within the existing layout. Defaults to the source seed.
- `--density 1` controls the minimum useful detour saved. Zero disables additions. Two accepts more marginal shortcuts.
- `--approach 35` keeps taps at least 35 m along the street from either end of its parent road.
- `--spacing 56` separates the new centerlines in metres. `--max-run 320` limits the search distance.
- `--one-way 0.4` is the probability of restricting deliveries to one direction, subject to an existing return path.

## Selection

Cast rays from interior street nodes in both directions along the nearest perpendicular snapped to 15°, and try the adjacent bearings. Stop at the first district centerline. Reject shallow crossing angles, incline endpoints, nearby unrelated streets, unsuitable relief and steep grades. Use a conservative distance from fixed land, protected areas, water and canals accounting for the raster half diagonal and sample spacing. Avoid mapped terrace entrances. Favor corridors along plot boundaries and in busy districts. Use 10 m local streets for sufficiently clear, gentle routes over 100 m, otherwise 4 m walking alleys. Grade caps are 6.5% and 8.3% respectively.

The planner ranks candidates by walking detour relative to the direct route, capped at three times its cost, with district, relief and boundary weights. It rechecks the detour as the network grows. Each new junction splits its parent edge proportionally, retaining the original aggregate cost. The two ends of each shortcut connect to the district graph. Local routes cannot cross each other. This pass does not build branches, interior intersections or cul-de-sacs.

Pavement is subtracted from affected plots. At least 74% of each original area must remain. Pieces of at most 1 m² are discarded and any other piece under 360 m² rejects the proposal. Remaining pieces share the original terrace ID and grade. New building entrances and revised drainage after detailed grading are outside this stage. The sampled street profile is a design overlay, with no change to the source ground. Existing pedestrian paths keep their original connections, including where they cross new streets.

## Files

- comparison.png shows the same 1.2 km window before and after. region.png is the full map.
- class.png, alleys.png, two_way.png, one_way.png and height.png use north-up 2 m pixels. For height, ignore zero and decode metres as pixel / 50 − 200. The exact XYZ centerlines and pavement polygons are in local.geojson along with replacement geometry for affected sites. Unchanged plots remain in the Stage 4 input.
- walk.json is undirected. delivery.json is a directed district and local road graph excluding inclines and walking alleys. Each has nodes keyed by ID and edges with u, v and minutes. Vehicles on one-way streets travel from start to end in local.geojson. Delivery times use 15 km/h on local streets and the existing parent times elsewhere.
- station_times.json records walking minutes before and after for the original entrances. Null indicates no walking path. summary.json counts entrances without weighting population, so these totals are separate from Stage 4 population coverage.

These are game layout heuristics. The optimizer measures walking detours and does not simulate capacity or signal timing.
