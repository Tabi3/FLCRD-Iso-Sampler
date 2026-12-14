# Stage 6 · Elevated platforms

Use matching Stage 4 and Stage 5 outputs. Each input can be a directory or the compact ZIP from the graph and local street releases. Inputs stay unchanged.

```sh
python -m pip install -r requirements.txt
python podium_demo.py Network-data.zip Local-data.zip --out stage6
STAGE4=Network-data.zip STAGE5=Local-data.zip python -m unittest -v test_podium test_local
```

For a fresh city, run these commands in order.

```sh
python district_demo.py --seed 7 --layout graph --compact --out stage4
python local_demo.py stage4 --out stage5
python podium_demo.py stage4 stage5 --seed 7 --limit 64 --spacing 120 --lift 22 --variation 10 --shade-weight 1 --out stage6
```

Use a fresh output directory. The podium seed governs site ranking and height variation on the existing geography. The limit is a cap for the whole region. Spacing is the minimum gap between decks in metres. Lift is the nominal rise above median terrain. Variation adds a random offset between minus half and plus one times its value. Elevations round up to 2 m steps with extra clearance for rising terrain.

## How sites are chosen

Pairs of street nodes on the same district corridor supply two approaches. The street must be an arterial, boulevard, transit street or service road. Both nodes must have a walking route to transit and a delivery connection. Local street junctions are excluded. The deck aligns to a 15° bearing across plots on both sides of that street. Three alternative widths and a set of support sizes and shifts are tried. Fixed and protected ground, water and canals exclude the whole deck. The remaining ground plots come from the Stage 5 pavement cuts.

Each platform requires four inhabited support buildings, a flat 2 m thick deck and two separate lift cores. These are game layout assumptions. The supports must cover at least 21% of the footprint and every deck point must be within 37 m of one. Use --min-bearing and --reach to change these filters. Each upper plot starts rectangular. After allowing for ramp halls and stairs it must overlap its own support by at least 55% of the plot area and stay within 9 m of that support. The solver screens for 9 m underside clearance over sampled terrain and nearby street profiles. These geometric checks do not establish structural capacity. Tower loads, foundations, ventilation, fire safety and detailed drainage require separate design.

The ranking weights upper plot area and mean shaded street area by district intensity, land use and actual walking time to a station. Set --shade-weight 0 to rank without the shade term. A seeded multiplier varies the result. Greedy spacing keeps selected sites separate. Both lift approaches and the unpowered routes reach two different points on one underlying street. A closure of the entire street can still disconnect deliveries. This pass does not create new skyways or rail alignments.

## Measurements and files

- **detail.png** shows the highest-ranked selected site, a schematic noon shadow on median ground, both plans and a transverse section. **region.png** highlights decks in gold. The section uses raster ground heights and shows the upper building pads. No towers or interiors are generated.
- **platforms.geojson** uses local metres. Deck and upper plot elevations are attributes. Path lines have XYZ coordinates. Apply ground_remainder by parent ID to replace affected Stage 5 sites. A support building occupies its entire marked footprint. Residual pieces may be too small for buildings. The service spine feeds the upper plots via short access aprons. Lift cores are shared by pedestrians and deliveries.
- **walk.json** and **delivery.json** include the preceding networks plus the new connections. Walking edges are undirected and delivery edges directed. Lift costs include a fixed wait. Route times are minutes.
- **platforms.json** records the configuration, scores, street nodes, areas, clearances and coordinate transform. Gross deck area includes plots, circulation, planting and margins. Upper plot area measures available footprint. Ground reservations include supporting buildings and driveways. These measures do not predict net habitable floor area.
- **deck_id**, **access_hall**, **support**, **upper_plot**, **garden**, **service** and **lift** PNGs encode platform IDs at 6 m resolution with zero outside. An unresolved lift is marked at its nearest pixel. Use vector boundaries for small features. **deck_z.png** stores absolute elevation as unsigned 16-bit values. Ignore zero and divide by 50 then subtract 200 for metres.
- **shade_09**, **shade_12** and **shade_15** represent equinox local solar times. Each receiving pixel projects toward the sun at the region latitude until it reaches the deck height. The masks exclude fixed ground and supports. **shade_count** sums the three binary exposures. The mean shaded areas average those three samples, counting overlapping shadows once. Street estimates include local routes at raster sampling resolution. These estimates omit weather, seasonal changes, other buildings and pre-existing terrain shade.


## Passive mobility and outage testing

The podium command also solves the whole district and local network. Stage 4 and 5 files remain unchanged. Use the final walk.json and delivery.json for routing. The city can run this pass alone with --limit 0. The graph is available in Python as Podiums(...).generate().passive.

Each site must fit two folded staircases in separate support buildings, a dedicated walking and cycling ramp, and a separate single-lane service ramp. The service ramp assumes alternating directions for light vehicles. Coils have opposite entry and exit tangents. The walking ramp has an 8.5 m centerline radius and a maximum 6% centerline grade. The service ramp uses 9 m and 10%. Minimum vertical pitch is 2.65 m and 3.75 m respectively. Upper plot and garden reservations exclude the upper access halls. Access hall rasters indicate the near-deck reservations. Overlapping turns require the 3D vector export.

The ground pass takes the horizontal alignment of earlier access links and tries a continuous grade or stair flight envelope between their actual endpoint heights. It fits three-run switchbacks on selected inclines, station approaches and terrace connections. It also searches up to --walk-radius metres (100 by default) for alternate gentle connections from disconnected plots to station-connected streets. The new connections are proposals requiring grading. Street grade screening conservatively uses the parent road's maximum grade. The rolling threshold --roll-grade defaults to 0.065. Rolling indicates a step-free centerline for layout analysis. It does not establish wheelchair accessibility, bike lane separation or compliance with accessibility standards. Stairs represent flight slopes and landing paths. Detailed treads, portals, ramp walls, turning envelopes, conflicts between corridors, drainage and earthworks need later design.

* **passive.geojson** contains XYZ paths, widths, grade, horizontal location, endpoint IDs and route numbers. **stairs.png**, **switchbacks.png**, **service_ramps.png** and **step_free.png** show the new paths only, at 6 m resolution. The last map includes the gentler switchbacks.
* Filter walk.json edges to passive=true for a power-free walk. Filter further to rolling=true for step-free access. Use minutes for walking and cycle_minutes for a conservative cycling estimate, with slow shared ramps. The intermediate passive nodes allow two paths between the same endpoints. Geometry is stored once per route in passive.geojson. Both directions of each vehicle ramp reference the same route. Remove lift edges from delivery.json to test vehicle access without power.
* **outage.png** compares foot and step-free access across matched plots. The test removes powered inclines, lifts and unverified hub transfers. It measures shortest paths to mapped rail, metro and tram nodes. It makes no assumption that trains can operate during a blackout. The baseline retains original ramp_walk labels. The final pass rechecks those alignments against the grade limit. Counts refer to original plot entrances, unweighted by population. Some remain disconnected. Ground access from an upper plot does not guarantee a continuous route onward to transit.
