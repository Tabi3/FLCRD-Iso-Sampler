# City Atlas

[Stage 1 geography](GEOGRAPHY.md) generates the coastal region, nested detail window and traversal graphs independently of city construction.

[Stage 2 regional planning](REGIONAL.md) places settlements and tests conceptual transport corridors against a radial network on the same geography.

[Stage 3 infrastructure](INFRASTRUCTURE.md) converts a regional plan into graded 3D routes, interchange links, canal excavations and a new drainage surface.

[Stage 4 districts](DISTRICTS.md) fits arterial cells, subdivides street-facing plots, then builds stepped terrain, vertical links and a connected mobility graph.

[Optional graph search](DISTRICTS.md#graph-search) compares destination-led streets with the hybrid layout on shared geography. Run `python district_demo.py --seed 7 --layout graph --compare --out network7`.

[Stage 5 local streets](LOCAL.md) fits pedestrian alleys and delivery streets into the graded plots. Run `python local_demo.py stage4 --out stage5`.

[Stage 6 elevated platforms](PODIUM.md) adds supported decks, stairs, service and cycle ramps, citywide passive routes and station access maps with lifts offline. Run `python podium_demo.py stage4 stage5 --out stage6`.

Generate multilayer streets, elevated districts, terrain, transit and raster layers from a seed. Run the commands below from the `city-gen` directory. The generated maps, SQLite database and Blender scene are reproducible locally.

![Station district with terraces and rail profile](docs/oblique.webp)

[Ground plan, support footprints and section](docs/atlas.webp)

## Seed 7 • Cell platforms and railways

![Rail and terrain](docs/cell_rail_terrain.webp)

    python demo.py --seed 7 --platform-cells 2 --out city7
    python vertical_view.py city7
    python terrain_rail.py city7
    python layers.py city7
    python sheets.py city7
    python oblique.py city7
    python test_platform_cells.py city7

Use `--platform-cells 1` for single cells or `2` to prioritize connected pairs in the same district, falling back to single cells. Zero retains the original terrace generator. Cell platforms follow the union of their source cells with a 26 m perimeter setback for streets. One flat roof replaces the stepped terraces in this mode. Ground streets and the graded terrain remain below. Cell roofs use the local median ground height plus a seeded offset. The default base is 20 m. Use `--deck-variation 16` for staggered low, medium and high sites or zero for a uniform offset. Offsets are clamped to 16–42 m. The deck's `source_cells` and each cell's `platform` and `platform_z` identify the elevated surface. Candidate sites need interior space, bearing area and two ramp approaches. Some seeds may have fewer qualifying sites.

![Station and express profile](docs/cell_oblique.webp)

Metro planning runs after parcels and station buildings are placed. Two open lines search directional corridors for street nodes near occupied plots and existing stations. They meet near the core at different depths with a walking transfer. A southeast branch is optional. Stops have tangent approaches and curved segments between them. The map shows transfers as double rings. These are planning curves with no train operations or minimum curve radius simulation. Express rail depends on an accepted station platform. Regional rail depends on an available corridor.

The rail report also writes aligned `levels/base_relief.png` and `levels/terrain_relief.png` with 5 m contours. Use `layers.npz` for numeric sampling.

## Vertical connections and waterways

![Elevated links and channels](docs/vertical.webp)

The site cap defaults to six. The planner tries both orientations of a cell and varies the separation of site centers. Direct elevated links use shortest paths on the primary road network between rooftop street ends. Each span stores its source and destination site and the supporting road IDs in `hosts`. Smoothing rounds turns and the profile can rise above existing crossings. Routes with insufficient clearance or approach distance can be skipped. This is a geometric screen, not a complete collision or structural analysis.

Seeded valleys and depressions establish natural water. Before street planning, `--canals 1` searches for a low-cost channel between the river and the southern edge. Two requests a second outlet in the north. Zero preserves only natural water. The default `--canal-width 32` is in metres. Banks and beds are cut into the terrain before grading. Protected land can prevent channel construction. Water uses a common level without a flow simulation. The aligned overlays include `natural_water.png`, `canal.png` and `span.png`.

Scene JSON export is disabled by default. The optional importer requires running the generator with `--export-scene`.

## Rebuild

Python 3.11 or 3.12, Shapely with GEOS 3.12 or newer, and Blender 4.3 for the optional scene. Use a fresh folder when changing settings.

    python -m pip install -r requirements.txt
    python demo.py --out sample --seed 42 --layout hybrid --pixels 1536
    python test_city.py
    python sheets.py sample
    python layers.py sample
    python hierarchy_view.py sample
    python oblique.py sample
    python compare.py
    python region.py
    python stress.py

The regression test checks the seed 42 default. The report scripts use the first accepted site. The section samples the raster across its rail axis. The oblique view draws local volumes from the same world, with a vertically exaggerated rail profile below. The buildings and rail passage are schematic.

## Road hierarchy

![Six stages of the road plan](docs/hierarchy.webp)

1. Map water and terrain reserves. Keep components touching the map edge and interior barriers occupying at least 4% of the map and spanning at least 35% of its width or height. Explicit masks bypass this size filter. Ordinary parks are assigned within blocks after street planning.
2. Compare 23 straight east–west corridors by grading work, water crossings and proximity to the center. If needed, compare paired 45° or 90° turns with a 210 m radius. The design profile limits grade to 4.5%. The search uses a central bend location and fails explicitly if no candidate clears the reserves. Frontage streets follow the selected highway at 38 m offsets.
3. Form district polygons from the frontage roads, local highways, map edge and perimeter roads around water and protected areas. Fit each polygon separately using its own orientation, spacing and seed. Hybrid mode uses local Voronoi patches or a single layout for smaller divisions. The cell layer excludes the highway corridor and reserved land.
4. Reconcile the fitted roads at shared boundaries. Keep major approaches 75 m from fixed corners. Align close opposing arms when feasible and reject competing approaches within 70 m. Add crossings between frontage roads with at least 180 m between highway junctions. Short bridges up to 185 m reconnect opposite banks. The preview highlights these connectors in gold.
5. Subdivide each resulting cell into minor streets and alleys. Filter minor junctions within the final 35 m of an approach. The exported road graph uses shared XYZ endpoints at connections.
6. Attach ground entrances for platforms only at highway, frontage or district main nodes. Junctions shared with minor roads are excluded. This restriction applies to connections, so ramps can cross over local streets.

Use `--local-highways 2` to request two cross-town highways. The default is one and the supported range is 0–5. The planner samples bearings from 30° west to 30° east of north in 10° steps and scores dry routes by relief, position and a seeded bearing preference. It skips corridors without room. Local highways cross the intercity highway at grade. Their skyways pass above its skyway with separate approaches at the map edges. Deck footprints keep 25 m clear of local highway centerlines. Platform links still target the intercity skyway.

The intercity road class remains `highway`. The new classes are `local_highway` and `boundary`. Skyways identify their road class in `host`. The aligned overlays include `local_highway.png`, `local_skyway.png` and `boundary.png`. Use the curve data for stacked skyway elevations at a single pixel.

Use a fresh output directory for each run to avoid retaining PNGs from earlier sites.

## Reserve shape

![Outline, default blend and rectangle](docs/reserves.webp)

Use `python demo.py --reserve-blend .35` to fill 35% of the gap in area between each outer outline and its axis-aligned rectangle. The planner grows the outline within that rectangle. Zero follows the outline and one uses the entire box. Road setbacks apply outside this shape. Compare three seed 42 plans with `python reserve_view.py`.

Use `protected_mask.png` for terrain protection, `protected_bounds_mask.png` for the planning exclusion and `levels/protected_bounds.png` for both. Validation checks full widths of roads, skyways, ramps, service routes, upper streets, tram, express and regional track against the planning exclusion. The regional line shifts inland or is omitted if no candidate clears the reserves. Underground systems have independent alignments and may pass below protected land.

## Highway and level exports

![City level overview](docs/layers.webp)

The main highway guides the skyway, parallel frontage streets, metro alignments and the selection of terrace sites. Each accepted site needs two distinct ramp approaches. Sky links use the available space between a deck end and the elevated trunk. The additional delivery street runs from one ground road to another beneath a supporting wing. A freight lift connects the delivery route to the deck. In the Blender export, the affected podiums are split into lower walls and upper floors above the opening. These links are planning geometry. The model does not simulate freight lift operations, lane changes or merge conflicts.

Running demo.py creates aligned level PNGs in `sample/levels/`. Use ground.png as the base and composite relevant transparent overlays without resizing. The site files isolate individual deck steps. The skyway, podium and terrace composites include their respective branches, delivery streets and upper lots. The service, sky_link and deck_ramp files can also be viewed in isolation. Rail routes and sewers have independent overlays. Transport PNGs represent systems that may change altitude along their length. Use the matching height arrays to recover the elevation. The main support mask still represents the full structural footprint above the passages.

## Building-supported districts

The planner samples district centers and ranks them with a seeded weighted draw. The weights fall exponentially with distance from the core and decrease on uneven terrain. The planner rejects sensitive areas, large elevation swings and sites without access. Each accepted footprint reserves the land below before ordinary parcels are created.

Two rows of buildings support the lower and upper slabs. Their footprints exclude street corridors and the central rail passage. A site needs bearing footprints on both sides, minimum plan coverage, and a maximum plan distance to a bearing footprint. Upper buildings fit inside these footprints after reserving upper roads. Selected towers share a foundation ID and vertical access with a building below. Shorter independent buildings can fit under the deck. A tower's floor count describes the part above its slab.

The first complex also hosts a continuous express alignment with a tunnel, a short surface station, a climb through the station gallery and a viaduct. The planner favors the wetter approach for the viaduct. Track endpoints are joined in the train graph. Station access uses the walk graph. The profile is interpolated between control heights, so check actual terrain clearances and crossings for other seeds.

## Tuning examples

    python demo.py --layout quad --poles 2 --distortion .15 --out calm
    python demo.py --layout voronoi --sites 1 --grading .55 --out irregular
    python demo.py --sites 2 --deck-scale .86 --deck-height 22 --out sparse
    python demo.py --sites 0 --out ground_only
    python region.py --central-share .50 --coverage .88 --merge-distance 3500 --out outer

- --size-m sets the local square in metres, --block sets approximate local road pitch. The design was tested at 3000 m. --cells sets the target pitch as map width divided by this count, adjusted for each division. --poles requests disjoint edge rotations. Each changes up to four degrees. --distortion controls site jitter. --alleys sets service road probability in suitable blocks.
- `--sites` caps the number of complexes. Set it to zero or use `--max-city-levels 1` to disable them. `--terraces 0` or `--max-city-levels 2` uses one flat slab per site. Otherwise a second slab steps up 3.5–6 m according to the local relief.
- `--deck-height 20` sets the lower surface above median local ground in metres (16–36). `--deck-scale 1` scales horizontal dimensions (0.65–1.6). Sites without enough bearing area, clear access or suitable land can be skipped.
- `--min-bearing .38` is the minimum fraction of plan area occupied by supporting buildings. `--max-reach 36` limits how far any point of the deck can be from those footprints, in metres. These are visual geometry filters. They cannot determine safe spans, loads or tower height.
- `--core-x .52 --core-y .51` sets the local density center as fractions of map size from the southwest. `--core-falloff 6` controls site selection bias. `--earthworks 5` scales raised and lowered neighborhoods in metres. Water and protected land limit the changes.
- `--fringe-lot-scale 2.4` scales district plot targets toward the edge. `--fringe-vacancy .65` sets maximum vacancy probability. The `occupied` flag records eligibility before tile generation. An eligible plot may still be too small to build. The vacancy mask includes unused plots.
- --grading controls the strength of leveling from 0 to 1. --relief controls the noise amplitude. --mask accepts a north-up grayscale PNG with protected pixels at 128 and above. Keep the mask available for terrain regeneration. --water-level controls flooding. An artificial channel is also cut. Some projects need additional grade and bank checks.
- Seven POI locations, district names and target plot areas are editable in citygen/terrain.py. District grading strengths are in prepare(). Plot sizes are approximate. The building generator samples a few tiles around the middle and populates upper pads. Additional tiles can be generated with the Python API.
- region.py is an independent overview. --size is in metres. --centers accepts a JSON array of normalized [east,north] pairs. It uses the nearest eligible point for poor sites. Teal shows cores, lavender outer cities, ochre intermediate towns, gold radial links and mint lateral connections. The region does not embed the detailed demo. Its simplified street textures and routes are planning aids.

## Data and sampling

The local model uses metres from the southwest corner, +X east, +Y north. PNGs and arrays are north up, indexed [row,column]. Pixel center x=(column+0.5)*m_per_pixel and y=size_m-(row+0.5)*m_per_pixel. Read sample/map.json for scale and the z_min and z_max range shared by local 16-bit height PNGs.

    import numpy as np
    data = np.load('sample/layers.npz')
    road = data['road']
    deck = data['deck']
    # Each array is float32 metres with NaN outside the occupied surface.

In Blender Geometry Nodes use Non-Color for height, mask and ID textures. Sample the matching white occupancy mask separately. With normalized 16-bit height H use Z = z_min + H * (z_max - z_min). Use nearest filtering near boundaries, especially for masks and IDs. Integer labels in plot_ids, cell_ids and deck_ids use zero outside. A terrain pixel can also contain a road, deck, upper street, building roof, and underground tunnel. Sample each separately.

- base and terrain are continuous heights. cut_fill is signed modified minus original, including excavation. Protected mask pixels preserve the base. Water gives the water plane.
- road includes alleys and bridge roads. major, alley, oneway and bridge select subsets. Above it deck gives slab top, support gives the roof of a bearing building, lot gives raised plot elevation, deck_ramp and upper_street give road elevations. The bent mask marks simpler transport bridge supports. building and upper_building are roof levels for the selected buildings.
- metro_a and metro_b keep independent rail elevations. tram, regional_train and express follow track heights. sewer combines passages, collector and branches. Shafts, lifts and stations have masks. For multiple heights within a category, vertical shafts or room connectivity, read the 3D model.

## Python and Blender

    from citygen import World
    w = World.load('sample/sample.citydb')
    tile = w.generate_tile(5, 5, detail='interiors')
    w.save('expanded.citydb')
    w.export_blender('expanded.json')

Use World.load(path,bounds) for spatial read-only selection. Route with w.route(start_xyz,end_xyz,mode='walk') at actual graph endpoints. Other modes are drive, train and tram. Blender edits stay local. To create a fresh scene from the JSON use the following command.

    blender -b --factory-startup --python-expr "import bpy;bpy.ops.wm.read_factory_settings(use_empty=True)" -P import_city.py -- sample/scene.json atlas.blend

Collections group curves, strips, platforms, terrain and buildings. Toggle overlays and hide the terrain and plots to inspect underground features. Cell planning boundaries are hidden by default.

## Validation and limits

The output of `python test_city.py` gives the example counts and maximum ramp grade. test_city.py checks connected walking, routes from room centers to entrances, tile-order consistency, actual raster support and ramp exclusions, mask alignment, original protected heights and the fit area. stress.py checks zero and two local highways, five other seed/layout combinations, single slabs and no decks. Results for other settings can vary.

This is a procedural planning model. It does not model foundations or load paths, or certify structural loads, every 3D conflict, sight lines, flood flow, parcel frontage or vehicles turning onto ramps. Stations and sports venues are simplified sites. Sewer linings and interiors are schematic. Single-category height maps retain a single surface per pixel. Curves remain the geometry source. Network connections are graph links and may lack physically modeled doors, shafts or sidewalks. Regional and detailed generators are independent. On-demand development is local, and full world streaming and automatic cross-scale reconciliation remain future work.
