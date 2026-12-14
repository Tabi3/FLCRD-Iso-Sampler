# Stage 2 · Regional urban planning

The planner reads a Stage 1 coastal region or generates one in memory. It reserves land for settlements, transportation and ecological corridors. The original terrain and legacy city generator remain independent. The planning model does not excavate waterways, build streets or produce a scene.

## Run

Use Python 3.11+ on Linux. Generating new geography requires g++ with C++17 support. Reusing an existing region skips this step. Install DejaVu Sans for consistent map labels.

```sh
python -m pip install -r requirements.txt
python regional_demo.py --region stage1/region --out stage2
python regional_demo.py --seed 7 --resolution-m 24 --out preview
python regional_demo.py --seed 7 --compare --out full
python regional_demo.py --help
python -m unittest -v test_geography test_regional
python check_regional.py > validation.jsonl
```

For a downloaded Stage 1 dataset, point --region at the directory containing metadata.json and layers.npz. When using saved geography, --seed changes only the regional planning seed. --compare additionally generates four independent reference maps at --resolution-m using the default planning settings. The validation sweep accepts --cache with Stage 1 regional directories named SEED-STEP, for example 7-6. Missing regions are generated in memory.

```python
from citygen.regional import RegionalConfig, RegionalPlan, load_region

region = load_region("stage1/region")
plan = RegionalPlan.generate(region, RegionalConfig(seed=7, population=600000))
minutes, stops = plan.path(0, 1)
tile = plan.sample("strategy", x=1968, y=3984)
plan.export("regional")
```

## Interpretation

- Development constraints use 24 m blocks. Any original preserve or water pixel flags the whole block. All wetlands exclude settlements. Connected wetlands of at least 5 hectares on the planning grid and steep forest reserves also block land services. Smaller wet margins and rivers require explicit spans. Coastal approach lanes stop offshore, with the remaining terminal connection recorded separately.
- Centers occupy the connected 48 m terrain component with the most eligible sites. Their separation uses travel impedance. Growth starts from these sites, responds to transit proximity and joins adjacent urban patches. A settlement ID identifies the center of influence. An agglomeration ID identifies a contiguous developed footprint. A central system may include nearby secondary centers. Coverage and central area share are soft objectives. The planner leaves isolated land open when a crossing would be infeasible.
- Network design starts from a minimum spanning tree and adds direct services where predicted time savings justify them. Up to five rounds update activity, trips and services. Convergence means under 2% of origin share shifted. A physical corridor can host several services. Transfers are allowed at service endpoints. A crossing on the map does not automatically create an interchange.
- Activity is normalized to one residential unit and 0.52 employment units unless a population target is supplied. Origin and destination fields are summed through 192 m zones into center catchments, including a small allowance for external trips. Morning, evening, leisure and freight use gravity models with different travel-time decay. Trip shares sum to one separately for each scenario.
- Times are illustrative service estimates with a boarding penalty. They exclude local access time, timetables and vehicle-level congestion. The four scenarios share a corridor graph. Freight represents logistics pressure on these corridors. A peak share above twice the service mean flags a capacity review. It does not establish a measured overload.
- The radial benchmark reuses the same nodes, geography and origin–destination matrices. Weighted metrics use 35% morning, 30% evening, 20% leisure and 15% freight. Accessibility measures the share of origin mass within 15 minutes of another sampled origin, including same-center pairs. Circuity compares shortest network distance with straight-line distance. Closures remove one service or every service on a given physical span. Extra trip time caps at 120 minutes and disconnected demand is reported separately.
- Greenways, retention, recreation and wind-aligned open strips exclude development. Canals are low-relief candidate connections between separate inland water components. Hydraulic feasibility, bridge geometry, port access and construction are later design tasks. The grading target blends local smoothing and 6 m terraces with natural ground. Earthwork volumes are preliminary cell sums.

## Controls

All fractional controls range from 0 to 1. Urban coverage must be positive. Core area share and concentration adjust the central system and secondary centers. Merge distance multiplies spacing, so lower values allow closer centers. Maximum travel distance bounds new center selection and additional direct routes. Transit priority affects express links, boarding cost and growth. Industry and mixed use tune specialization. Verticality and terraform intensity control floor capacity and grading. Ecology, wind alignment and canal preference change land reservations. Orientation step must divide 180°. Randomness and symmetry modify the center selection field. Geography can break symmetry. Use seeds for reproducibility.

## Products

| File | Meaning |
|---|---|
| layers.npz, layers/ | Scientific arrays and individual PNGs at 24 m |
| metadata.json | Configuration, affine transform, classes and PNG scales |
| detail/ | Ten north-up views resampled to 1.5 m in the Stage 1 window |
| plan.geojson | Local east/north metres, exact planning polygons, centerlines, spans and gateways |
| network.json | Node attributes, service sequences, loads, closure impacts and marine approaches |
| terrain_48m.npz | SciPy CSR graph of terrain travel impedance |
| services.npz | SciPy CSR graph of service minutes between zero-based node IDs |
| demand.npz | Scenario × origin × destination shares, cached minutes and 192 m activity totals |
| stats.json | Coverage, performance, comparative mobility and shared-span closure results |
| atlas/ | Twelve review plates and optional four-seed comparison |

Use NumPy to load arrays and scipy.sparse.load_npz to read graphs. Terrain IDs run row-major from the northwest, with cell centers at 48 m spacing. Settlement raster value zero means no development. Positive values equal the zero-based center ID plus one. For continuous PNGs multiply the raw sample by png_scale then add png_offset. Decode masks as booleans. The detail grid maintains regional cell values and IDs. Its finer sampling does not add parcel-level information or divide activity totals. Sum the original planning cells when computing totals.

Stage 1 sample spacing must divide 24 m and regional width must be divisible by 192 m. Use a fresh directory per output. Validation errors identify infeasible constraints, disconnected services or unsupported grids.
