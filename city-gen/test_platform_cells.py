"""Regression checks on demo.py --seed 7 --platform-cells 2."""
from pathlib import Path
import sys
import networkx as nx
import numpy as np
from shapely import Polygon,LineString,union_all
from citygen import World

root=Path(sys.argv[1] if len(sys.argv)>1 else 'city7')
w=World.load(root/'sample.citydb')
assert w.config.seed==7 and w.config.platform_cells==2
features=list(w.select())
decks=[f for f in features if f['kind']=='deck']
assert {len(f['source_cells']) for f in decks}=={1,2}
used=set()
drive=w.graph('drive')
hub=next(tuple(f['points'][0]) for f in features if f.get('road_class')=='highway')
for d in decks:
    i=d['site']
    ids=d['source_cells']
    assert not used.intersection(ids)
    used.update(ids)
    cells=[w.entities[f'cell:{k}'] for k in ids]
    assert all(c['platform']==i and c['platform_z']==d['elevation'] for c in cells)
    footprint=union_all([Polygon(c['points']) for c in cells])
    deck=Polygon(d['points'])
    assert footprint.geom_type=='Polygon' and deck.hausdorff_distance(footprint.buffer(-26,join_style=2))<.01
    assert all(p[2]==d['elevation'] for p in d['points'])
    bearing=union_all([Polygon(f['points']) for f in features if f.get('site')==i and f['kind']=='support'])
    assert bearing.buffer(w.config.max_reach).covers(deck)
    assert bearing.area/deck.area>=w.config.min_bearing
    assert sum(f['kind']=='deck_ramp' and f['surface']==i for f in features)==2
    assert any(f['kind']=='sky_link' and i in (f['site'],f.get('destination')) for f in features)
    for f in features:
        if f['kind']=='upper_street' and f['surface']==i:
            assert deck.buffer(.01).covers(LineString(f['points']))
            endpoint=tuple(f['points'][0])
            assert nx.has_path(drive,hub,endpoint) and nx.has_path(drive,endpoint,hub)
    print('Site',i,ids,round(deck.area),'square metres')
a=np.load(root/'layers.npz')
assert not np.array_equal(a['base'],a['terrain'])
for k in ('metro_a','metro_b','tram','express','regional_train'):
    assert np.isfinite(a[k]).any()
for f in features:
    if f.get('structure')=='gallery':
        assert Polygon(w.entities['deck:1:0']['points']).buffer(.01).covers(LineString(f['points']))
assert not w.validate()['errors']

# Metro lines have distinct terminals, a branch and walkable interchanges.
metro=nx.Graph()
for f in features:
    if f['kind']=='metro':
        metro.add_edge(tuple(f['points'][0]),tuple(f['points'][-1]))
assert nx.is_forest(metro) and nx.number_connected_components(metro)==2
assert sum(d==1 for p,d in metro.degree)==5
assert sum(d==3 for p,d in metro.degree)==1
walk=w.graph()
for f in features:
    if f['kind']=='station':
        assert tuple(f['points'][0]) in walk
    if f['id'].startswith('station:'):
        assert tuple(f['points'][0]) in metro
for k in ('halt:6','interchange:0'):
    p=tuple(w.entities[k]['points'][0])
    assert any(q in metro for q in walk[p])
assert any(f['id'].startswith('transfer:') for f in features)

from citygen.terrain import prepare
from dataclasses import replace
from PIL import Image
prepare(w)
assert len(decks)>3 and np.ptp([d['ground_offset'] for d in decks])>12
spans=nx.Graph()
elevated=nx.Graph()
for f in features:
    if f['kind'] in ('upper_street','sky_link','skyway'):
        elevated.add_edge(tuple(f['points'][0]),tuple(f['points'][-1]))
    if f.get('hosts'):
        spans.add_edge(f['site'],f['destination'])
        assert all(w.entities[key]['road_class']!='minor' for key in f['hosts'])
        delta=np.diff(f['points'],axis=0)
        assert np.max(abs(delta[:,2])/np.linalg.norm(delta[:,:2],axis=1))<.1
assert nx.is_tree(spans) and len(spans)==len(decks)
for d in decks:
    assert nx.has_path(elevated,tuple(w.entities[f"upper:{d['site']}:1"]['points'][0]),
                       tuple(w.entities['sky:60']['points'][0]))
assert w.canal.intersects(w.natural_water)
assert any(f.get('bridge') and LineString(f['points']).intersects(w.canal) for f in features)
assert all(Polygon(f['points'],[[(x,y,0) for x,y in h] for h in f['holes']]).disjoint(w.canal)
           for f in features if f['kind']=='cell')
without=World.create(replace(w.config,canals=0))
prepare(without)
assert without.canal.is_empty and without.natural_water.equals(w.natural_water)
assert np.min(w.terrain-without.terrain)<-3
other=World.create(replace(w.config,seed=73,canals=2))
prepare(other)
assert not w.natural_water.equals(other.natural_water)
assert other.canal.area>0
