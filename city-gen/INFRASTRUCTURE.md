# Stage 3 · Regional infrastructure

This Python package builds a preliminary game-world infrastructure model from a Stage 1 region and Stage 2 regional plan. It preserves both source datasets. The authoritative transport geometry consists of metric 3D polylines. Terrain, clearance and occupancy rasters supplement the vector network. Stage 3 does not create a Blender scene.

## Run

Use Linux with Python 3.11 or newer, g++ supporting C++17 for the drainage kernel, and DejaVu Sans for map labels. Run from the city-gen directory or extracted source archive.

```sh
python -m pip install -r requirements.txt
python infrastructure_demo.py --seed 7 --out stage3
python infrastructure_demo.py --region stage1/region --plan stage2 --out revised
python infrastructure_demo.py --help
python -m unittest -v test_infrastructure test_regional test_geography
```

Point --region to the directory with Stage 1 regional metadata.json and layers.npz. Point --plan to the extracted Stage 2 data directory. Supply both paths, or omit both to generate everything in memory. The default 6 m region is supported. Reduced 24 m previews do not resolve transport widths. Use a fresh output folder.

```python
from citygen.infrastructure import Infrastructure, InfrastructureConfig, load_plan

plan = load_plan("stage1/region", "stage2")
design = Infrastructure.generate(plan, InfrastructureConfig(pier_spacing=48))
minutes, nodes = design.path(0, 1)
terrain = design.layers["elevation"]
design.export("stage3")
```

In-memory generation accepts a RegionalPlan generated from a full Geography object. The smaller Stage 2 geography loader omits rainfall and water depths. Use load_plan for saved data. Seed choice belongs to the source region and settlement plan.

## Placement and vertical design

Shared Stage 2 service links become physical chains. Rail stubs connect to a trunk serving the core. Highway routing uses an eight-heading graph, penalizes turns and allows 45° and 90° direction changes. Rail and local alignments can straighten inside a screened corridor. Tangent arcs round bends where the width and land constraints permit. Where reservations are too narrow, the model reduces radius and flags the alignment for review.

The following values are game design assumptions. They are tunable through DESIGNS in the layout module and recorded in metadata.

| Mode | Width | Grade cap | Preferred radius | Speed ceiling |
|---|---:|---:|---:|---:|
| Regional and freight rail | 12 m | 3.2% | 260 m | 100 km/h |
| Metro | 11 m | 4.5% | 140 m | 65 km/h |
| Highway | 24 m | 5.5% | 180 m | 80 km/h |
| Tram | 8 m | 6.5% | 32 m | 35 km/h |
| Walking and cycling | 5 m | 8.3% | 10 m | 15 km/h |

A sparse linear program fits elevations with hard grade limits, common junction heights, nearly level station approaches and a penalty on gradient changes. Structures follow elevation relative to the ground. The design checks sampled centerline separation between different modes with overlapping widths. The reported gap is vertical centerline distance. Vehicle envelopes, slab thickness, structural capacity, safe stopping distances, switch geometry and easements require later design. Curves and vertical grades are discrete approximations. Speed estimates account for the tightest bend per section.

Stations are candidates. Multiple modes can have separate station nodes at the same ground location. A hub links their elevations with an assumed vertical transfer time. A geometric intersection alone adds no transfer. The graph permits two-way movement and models illustrative travel times. It does not model schedules, restricted freight services or congestion. Cached paths refer to this small regional graph.

## Terrain and water

Stage 2 grade targets blend into the original terrain. Surface roadbeds then reshape the ground locally. Elevated and tunneled sections retain their underlying terrain. The default grading fraction is 1. Setting it to zero disables district grading while retaining corridor earthwork and canal cuts. Height differences beyond 45 m trigger review. Foundation points are preliminary positions along viaducts, filtered against water and other routes. Their spacing is a target, not a structural guarantee.

Canals snap to natural inland water, then carve a bed with sloping banks where preservation masks permit. The model reruns Priority-Flood and D8 on the modified terrain and checks runoff, catchment conservation and downstream direction. The canal mask identifies excavation. It does not imply continuous water depth or navigability. Offshore approaches without a viable dry-land link remain deferred. No harbor dredging is performed.

Post-grading streams can intersect surface routes. Eight-connected groups in culvert_review identify these sites. Culvert proposals follow short D8 reaches with a falling invert and nominal cover. Long coincidences or missing inlet and outlet approaches stay open for further design. Hydraulic sizing, downstream outfall feasibility, erosion and flood modelling remain unresolved. These proposed conduits are separate features and do not alter the drainage simulation.

## Reading results

- **infrastructure.geojson** contains alignment components, stations, support candidates with base and deck heights, portals, crossings, channels and marine approaches in a local east/north frame. Coordinates are in metres with mean sea level zero. These coordinates are not longitude or latitude. A section's services list refers to zero-based Stage 2 routes. Negative IDs mark the new highway or railway extensions.
- **profiles.csv** gives section ID, chainage, horizontal coordinates, pre-corridor ground, centerline elevation, gradient and structure type at approximately 3 m intervals.
- **graph.json** contains nodes with XYZ coordinates, edge lengths and minutes. Nonnegative section IDs refer to profiles. Section −1 indicates access or vertical transfer and −2 indicates a pier. Use the order array with scipy.sparse.load_npz on travel_minutes.npz.
- **layers.npz** is the numeric source for all 35 seed 7 layers, including the new elevation, cut and fill, drainage receiver, catchment and runoff. Each mode has a mask and a corresponding _z height layer. Where multiple alignments occupy one pixel, use the vectors for the full stack. Use receiver and watershed IDs directly from NPZ.
- **layers/** contains north-up PNGs. Read masks as booleans. For continuous fields multiply by png_scale and add png_offset from metadata.json. **stats.json** records alignment exceptions, stage timings and hydrological checks. **atlas/** contains six review plates when generated through the CLI.

Seed 7 retains its natural harbor and leaves a ferry approach unconnected because the access point is behind a protected wetland. Both regional rail curves below the preferred radius and tall or deep structures are identified in stats.json. Review the proposed profiles before using the alignments as district boundaries.
