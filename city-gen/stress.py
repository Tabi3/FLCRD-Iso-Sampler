"""Smoke tests for solutions with and without terraces."""
from citygen import World, WorldConfig
from shapely import Polygon, union_all

for seed, mode, options in [
    (42, 'quad', {}), (42, 'voronoi', {}), (5, 'hybrid', {}),
    (7, 'hybrid', {}), (73, 'hybrid', {}),
    (42, 'hybrid', {'local_highways': 0}), (42, 'hybrid', {'local_highways': 2}),
    (42, 'hybrid', {'sites': 0}), (42, 'hybrid', {'terraces': 0}),
]:
    w = World.create(WorldConfig(seed=seed, layout=mode, **options)).plan_region()
    result = w.validate()
    assert sum(f.get('host')=='local_highway' for f in w.select()) == 32*w.config.local_highways
    assert result['walk_components'] == 1 and not result['errors']
    decks = [f for f in w.select() if f['kind'] == 'deck']
    if w.config.sites == 0:
        assert not decks
    else:
        assert decks
    for site in {f['site'] for f in decks}:
        slabs = [f for f in decks if f['site'] == site]
        assert len(slabs) == 1 + w.config.terraces
        wings = [f for f in w.select() if f['kind']=='support' and f['site']==site]
        bearing = union_all([Polygon(p['points']) for p in wings])
        extent = union_all([Polygon(p['points']) for p in slabs])
        assert bearing.area >= w.config.min_bearing * extent.area
        assert bearing.buffer(w.config.max_reach).covers(extent)
    print(seed, mode, options, len(decks), 'slabs', flush=True)
