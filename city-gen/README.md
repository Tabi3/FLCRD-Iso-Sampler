# City Atlas

Generate multilayer streets, elevated districts, terrain, transit and raster layers from a seed. Run the commands below from the `city-gen` directory. The generated maps, SQLite database and Blender scene are reproducible locally.

## Rebuild

Python 3.11 or 3.12, Shapely with GEOS 3.12 or newer, and Blender 4.3 for the optional scene. Use a fresh folder when changing settings.

    python -m pip install -r requirements.txt
    python demo.py --out sample --seed 42 --layout hybrid --pixels 1536
    python test_city.py
    python sheets.py sample
    python oblique.py sample
    python compare.py
    python region.py
    python stress.py

The test checks the generated seed 42 result. The sheet scripts are designed for the default three-site example. oblique.py assumes site 1 exists. Its camera is centered on that site and projects deck plan areas at its datum. The A–B section uses actual raster heights and projects piers within 10 m of the section. Vertical scale is exaggerated in both. The view is illustrative and building interiors are omitted.

## Tuning examples

    python demo.py --layout quad --poles 2 --distortion .15 --out calm
    python demo.py --layout voronoi --sites 1 --grading .55 --out irregular
    python demo.py --sites 2 --deck-scale .86 --deck-height 22 --out sparse
    python demo.py --sites 0 --out ground_only
    python region.py --central-share .50 --coverage .88 --merge-distance 3500 --out outer

- --size-m sets the local square in metres, --block sets approximate local road pitch. The design was tested at 3000 m. --cells controls the number of planning sites per side. --poles requests disjoint edge rotations. Each changes up to four degrees. --distortion controls site jitter. --alleys sets service road probability in suitable blocks.
- --sites caps local raised districts at six. --max-city-levels 1 disables decks. Each site is an independent elevation above a local high point. Increasing the site count does not stack complete floors. --deck-scale changes horizontal extent. --deck-height sets nominal minimum rise before local adjustment. Use scales around 0.8–1.1 and heights around 16–26 m. Sites without an acceptable ramp or footprint can be skipped.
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
- road includes alleys and bridge roads. major, alley, oneway and bridge select subsets. Above it deck gives slab top, support gives pier top, lot gives raised plot elevation, deck_ramp and upper_street give road elevations. Use terrain for pier bases. building and upper_building are roof levels for the selected buildings.
- metro_a and metro_b keep independent rail elevations. tram and regional_train follow track heights. sewer combines passages, collector and branches. Shafts, lifts and stations have masks. For multiple heights within a category, vertical shafts or room connectivity, read the 3D model.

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

The output of `python test_city.py` gives the example counts and maximum ramp grade. test_city.py checks connected walking, routes from room centers to entrances, tile-order consistency, actual raster support and ramp exclusions, mask alignment, original protected heights and the fit area. stress.py builds five other seed/layout combinations. Results for other settings can vary.

This is a procedural planning model. It does not certify structural loads, every 3D conflict, sight lines, flood flow, parcel frontage or vehicles turning onto ramps. Stations and sports venues are simplified sites. Sewer linings and interiors are schematic. Single-category height maps retain a single surface per pixel. Curves remain the geometry source. Network connections are graph links and may lack physically modeled doors, shafts or sidewalks. Regional and detailed generators are independent. On-demand development is local, and full world streaming and automatic cross-scale reconciliation remain future work.
