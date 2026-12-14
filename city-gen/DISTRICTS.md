# Stage 4 · Terraced districts and arterial streets

Run from the extracted source folder or city-gen on Linux with Python 3.11+, g++ supporting C++17 and DejaVu Sans. Generating a new seed runs the earlier stages in memory. Loading three matching regional exports skips that work.

```sh
python -m pip install -r requirements.txt
python district_demo.py --seed 7 --out stage4
python district_demo.py --region stage1/region --plan stage2 --infrastructure stage3 --out revised
python district_demo.py --help
python -m unittest -v test_districts
python check_districts.py > validation.jsonl
```

Use the 6 m Stage 1 region. Point each argument to the corresponding data directory containing metadata.json. Keep the output separate. When loading existing data, --seed controls district variation. When generating everything, it controls the whole region. For saved input use the district loader, which reads additional urban activity layers beyond the Stage 3 loader.

```python
from citygen.districts import DistrictPlan, DistrictConfig, load_infrastructure

source = load_infrastructure("stage1/region", "stage2", "stage3")
plan = DistrictPlan.generate(source, DistrictConfig(terrace_step=0.4, natural_terrain_bias=.65))
bench = next(b for b in plan.terraces if b["served"])
minutes, nodes = plan.path("hub/0", f"bench/{bench['id']}")
tile = plan.window("terraced", x=5100, y=8700, size_m=1200, resolution_m=1.5)
plan.export("districts")
```

## Graph search

```sh
python district_demo.py --seed 7 --layout graph --compare --graph-trials 12 --station-links 24 --resilience-weight 0.35 --compact --out network7
TEST_LAYOUT=graph python -m unittest -v test_districts
```

Use a fresh output directory. Omit `--compact` to include the full raster arrays in layers.npz. The default layout remains hybrid. With graph selected, `--compare` runs hybrid on the same infrastructure with the same station link budget and saves comparison.png and hybrid.json alongside the primary graph results. The image shows a single dense station neighborhood. The numbers cover the full region. Each layout generates its own plots, so the population denominators can differ.

1. Keep the existing district divisions and protected corridors. Within each district fix station approaches, job, housing, civic and activity destinations where available. The station anchor is a dry approach point within 1 km. It does not guarantee a passable station route.
2. Grow a pair of perpendicular spines and families of parallel streets. The local orientation field, destination pairs, modular spacing and optional T junctions provide alternatives. Straight runs use the 15° grammar. Node the lines against the district boundary, polygonize them and merge slivers. This replaces the cell fitting step inside each district. The regional plan and influence boundaries still use the earlier methods.
3. Evaluate up to 128 proposals per district. Trial zero is the regular reference grid. Route from destinations to up to 32 fixed population-weighted samples by shortest walking time with slope and approach costs. Repeat after closing the busiest segment between junctions. Minimize normal time plus the resilience weight times the closure delay, with penalties for irregular shapes, size variation and excess street length. The network portion is capped at 35 minutes, including stranded samples. This is a local estimate before final smoothing, profiles and district connections. It does not simulate congestion or prove a global optimum.
4. Apply the existing street, rectangular plot and stepped grading passes. On the finished walking graph, greedily select dry links to stations by remaining population-weighted time benefit, discounting long links. The objective caps walks at 45 minutes and awards five extra minutes of benefit for crossing the 15-minute threshold. Station links default to 24 in graph mode and zero in older modes. Set `--station-links 0` to isolate street design. Budgets are upper bounds.
5. Inspect search.json for candidate scores, districts.geojson for anchor locations, and stats.json for final access, canal checks, closure probes and query timings. The optimization arrays compare the first feasible proposal and the winner, averaged across districts. The station approach metric measures the gap from the district's approach point to a sampled street node. The separate mobility metrics use actual station nodes.

On seed 7 the search selected alternatives in 49 of 60 districts. The local closure estimate fell from 19.99 to 14.08 minutes relative to the first proposal. Mean shape penalty increased from 0.94 to 1.01. These are within-search comparisons. In the separate hybrid comparison, graph raised square cell coverage from 30.2% to 36.6% but left three triangular street blocks versus one. Station access before extra links was 58.5% for graph and 58.6% for hybrid. With 24 links each it was 66.7% and 65.5% respectively. Timing varies by machine.

## Plot-first grading

Stage 4 reads the natural relief from Stage 1 and the existing infrastructure terrain from Stage 3. It establishes protected ground and transport reservations, fits the arterial cells, solves street profiles and reserves the street widths. It then lays out the plots. Only after all plots have boundaries does it grade the land. The earlier regional terrain preparation and roadbeds remain inputs.

Each connected site has a target area based on its land use and transit access. The generator rounds the estimated number of lots to a whole number and divides site area by that count to get a common module. It tests the district grid and the tightest enclosing grid among six orientations spaced 15° apart. Recursive subdivision ranks 6 m cuts by expected rectangular coverage, side ratio, equal area and balance. A parent can remain intact if the split produces long strips. This is a local search with no guarantee of a global optimum. Both children must be connected, have at least three pixels of contact within two grid steps of a non-incline street footprint and meet the minimum area. Contact may span several streets. The road with the most contact pixels supplies the frontage elevation. The nominal widths range from 42 m for dense or hillside lots to 144 m for logistics. Target area is 1.65 times the squared width. Transit access reduces the target width. An unsplittable parent stays intact. Disconnected backland and small remnants stay unassigned. All boundaries use pixel-center ownership, so a plot outline can differ from a vector cell edge by part of a pixel.

## Shared grades and voxel steps

Plots touching along a raster edge share a grading group. Roads and gaps separate groups, so different blocks can still occupy different hillside elevations. A group's starting elevation is the median of a 70% existing ground and 30% frontage height blend. A plane fit to the local relief selects the steeper of the dominant district's perpendicular grid axes. All lots in a group drain along that axis with a gentle common fall. On sufficiently steep ground the generator assigns each entire lot to a lower, middle or upper row using its projected center. The row changes create abrupt vertical faces on the 6 m grid. Treads never divide a single plot. Neighbors at opposite tiers can differ by two risers plus the common grade.

The generator routes water to the ocean on the finished terrain and can raise a whole group to clear a depression. If more than 10 cm of ponding persists after the first correction, it removes the group's risers and tests all four district-axis directions against local spill elevations. It selects a direction that clears the threshold or gives the smallest residual depth. The regional pass checks the outlet again, with up to four grading iterations in total. Final hydrology runs independently. The 35 cm review threshold is a planning screen. This process cannot guarantee working storm drains during actual rainfall.

- `--plot-aspect 1.75` targets the plot long-to-short side ratio independently of cell fitting. Range 1 to 4. A secondary preference places the short side along the street. Corner lots, access and boundary constraints can change this.
- `--plot-scale 1.0` scales nominal widths. Try 0.75 for finer lots or 1.5 for larger sites.
- `--min-bench-m2 900` sets the minimum plot area.
- `--tread-run 60` sets the nominal horizontal row spacing in metres. Whole plots snap to a row so actual widths vary.
- `--terrace-step 0.4` sets the rise in metres before intensity scaling. Use zero for a continuous grade.
- `--drainage-grade 0.008` gives an 8 cm drop per 10 m of run.
- `--terrace-intensity 0.75` scales the riser to 30 cm by default. Zero retains the subdivisions and skips plot grading and bench routing.
- `--natural-terrain-bias 0.65` weights original relief against the infrastructure terrain when choosing the uphill axis.

Plot grading has no cut or fill budget. Earlier infrastructure footprints, water, reserves, parks and ventilation corridors remain excluded. The street grading pass keeps its separate grade and earthwork constraints.

The flat comparison uses a single median elevation across the entire urban mask. This is an extreme reference for earthwork volume. It does not represent a buildable alternative. Cut and fill in this stage are changes relative to Stage 3 alone.

## Streets and access

The planner fits grids inside surface divisions. Fourth harmonics combine contour, wind, shore and transport directions before snapping the dominant local axis to 15° increments. A regularized Voronoi fit produces shared vertices. Local patches allow irregular cells. The planner compares five cell spacings from 84% to 116% of the district pitch. At each spacing the quad and hybrid modes test 25 translations. It scores the resulting clipped and merged cells by area-weighted square coverage, rectangularity, side ratio, four-sided topology and deviation from the nominal area. At the default modularity, pure quad zones use undistorted sites. Clipped slivers and triangular pieces can join neighboring blocks before the street network is built. The choice weighs shared edge length, rectangular coverage and target area. Interior statistics exclude boundary cuts and merged fragments. The straight-edged cell proposal precedes street smoothing and clearance checks. Its boundaries are unsuitable as final property lines.

Each Stage 4 street chord follows one or two adjacent 15° bearings with fixed junction endpoints. Curves round the transitions. Interdistrict connections follow the same rule. The upstream regional network retains its alignments.

Street endpoint elevations are shared at junctions. Shortest-path upper and lower envelopes impose the grade limit over each road network. Steep connections can become inclined transit with service cabins. These have their own class and are excluded from vehicle length and grade figures. Roundabouts are reserved candidate sites. Highway ramps and access paths are preliminary alignments. Interchanges, structural checks, lane layouts and detailed pedestrian accessibility remain design work.

The planner checks for conflicts with Stage 3 modes and excludes unresolved road sections. Surface crossings of active paths are tagged for crosswalks. Terminal access uses a 12 m pedestrian grid. Serviceable terraces have a connected bench node. Unserved benches remain visible for review in the deferred mask and are excluded from allocation. Lift links represent candidate vertical circulation along access paths. The number of links is not a count of distinct built elevators. The walking estimate covers the population assigned to terrace footprints. The main route query uses general travel minutes. Twelve individual street closures test resilience from the core.

## Outputs

- **layers.npz** contains the numerical 6 m grids. original, regional_target, infrastructure, terraced and elevation distinguish natural ground, regional targets, Stage 3, graded plots and the final district surface. road masks the street_z samples. terrace_id and district use zero outside the corresponding feature. Subtract one from positive cell_id and street_id values to look up cell and road IDs. plot_id identifies the lot and matches terrace_id when grading is on. reserve_land shows unused available land inside cells.
- **layers/** contains separate PNGs. grading_group labels connected plots. tread uses 0 for ungraded and 1–3 for lower to upper. riser marks the north or west pixel at a tread change. Use metadata.json for units, class definitions and the scale and offset of each continuous image. Read masks as booleans and use NPZ for identifiers.
- **detail/** contains a 3.072 km window with 1.5 m spacing. Bench planes are evaluated within the 6 m pixels, preserving edge steps. Streets are redrawn from their vector alignments. This is a refined view of regional geometry.
- **districts.geojson** contains local east/north metric geometry, 3D street centerlines, junctions, terrace polygons, access paths and retaining edges. Each terrace carries its plot ID, parent cell, district use, tier, frontage road and frontage point. When grading is disabled the geometry is exported as plot instead. The dry access solver can reach a different street from the nominal frontage. Heights use mean sea level. Retaining edges store neighboring IDs and maximum exposure. Zero is unassigned ground.
- **graph.json** and **minutes.npz** contain the routing graph and its SciPy CSR matrix in the stored node order. **stats.json** records accessibility, earthworks, topology, closures, route timings and water reviews.
- **atlas/** contains 16 thematic maps, the projected hillside terrain and three terrain sections, a paired plot and elevation study and a voxel block study with exaggerated relief when grading is on. The same hillside appears in each study inset.

Hydrology is recomputed after grading using the earlier drainage model. The drainage_review mask flags surface intersections and pool_review identifies filled depressions over 35 cm on urban ground. These are open issues for stormwater design. Cooling estimates screen terrain shelter along seasonal airflow axes. No hydraulic, structural or airflow certification is implied.

[Stage 5](LOCAL.md) adds local streets and walking alleys to the exported district network. [Stage 6](PODIUM.md) adds elevated city platforms and support buildings.

## Allocation checks

Run `python compare_districts.py old_export new_export comparison.png` with matching regional grids. The default view favors a densely allocated window with square cell and rectangular plot shares representative of both regions. Use `--dense` to see the largest overlap in developed land.

- **square_cell** marks the underlying fitted cells that fill at least 80% of their minimum rotated rectangle and have a short-to-long side ratio of 0.75 or more. The cell_fit section uses vector areas before plotting roads.
- **rectangular_plot** marks individual plots with at least 80% fill and a long-to-short ratio between 1.35 and 2.5. This is a fixed reporting band for comparing configurations.
- **near_square** is retained for compatibility. It marks lots occupying at least 80% of their minimum-area rotated rectangle with a short-to-long side ratio of at least 0.75. The test uses the actual 6 m footprint, including stair steps and missing corners.
- **allocation** in stats.json reports area-weighted rectangularity and aspect. Triangle counts use closed street-centerline faces above 400 m² simplified at 8.5% of the square root of their area. This is an estimate of triangular blocks. Y junctions remain available.
- **straight_runs** counts collinear runs of at least 20 m along individual district streets. The off-axis tolerance is 0.01°. **bearing_15_share** also includes curves and short transitions, weighted by length.
- **district_size_share** counts the fraction of plots within 25% of their own district's median area. Comparisons apply to district sizes independently, allowing industrial and residential modules to differ.

## Seed 7 results

Near-square cell coverage rose from 5.15 to 8.54 km² of the 28.32 km² district mesh. The rectangular plot band covers 5.71 km², up from 1.72 km². The median plot ratio changed from 1.42 to 1.73. Total plot area moved from 19.02 to 18.91 km². The number of triangular street faces went from zero to one out of 809. All 3,048 straight runs at least 20 m long met the 15° rule.

The graph connects 4,346 lots. Median neighboring height difference is 0.47 m. Stormwater review covers 58 crossings and 61,056 m² of potential urban ponding outside plots. Some boundary and single-frontage sites still produce deep or irregular lots.

## Canal crossings

Use the Stage 3 excavated footprint for canals. The district water mask also includes natural water. Recomputed streams and drainage_review are separate flood and drainage screens.

Stage 3 now checks both sides of each corridor against canal pixels, including a margin for the alignment sampling interval. The design envelope uses 6 m above the nominal canal level (bed plus configured depth) or 10 m below the bed, measured to the alignment. It is a game layout constraint. Stage 4 checks the full district street widths, 8 m ramp corridors and access centerlines against canal pixel polygons. Saved Stage 3 inputs with a detected clearance conflict require regeneration.

In Stage 4, canal, canal_bridge and canal_tunnel are separate masks on the regional and detail grids. On the transport overview blue covers the tunnel and gold marks the bridge. The canal_audit field in stats.json groups regional overlap pixels by transport mode and reports the minimum absolute alignment-to-bed separation for each crossing. A plan-view overlap with a tunnel or bridge does not create a junction.
