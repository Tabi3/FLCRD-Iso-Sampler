"""Regression checks on the included seed 42 example."""
from citygen import World
import networkx as nx
import math,numpy as np,json
from PIL import Image
from collections import Counter
from shapely import Polygon,union_all,LineString
w=World.load('sample/sample.citydb')
a=np.load('sample/layers.npz')
def mask(k):return np.array(Image.open(f'sample/{k}_mask.png'))>0
tests=w.validate()
assert not tests['errors'] and tests['walk_components']==1
assert len(json.load(open('sample/scene.json')))==len(w.entities)+1
for k in ('road','water','protected','building','deck_ramp','regional_train'):
    assert not (mask(k)&mask('support')).any(),k
for k in ('lot','building','upper_building'):
    assert not (mask(k)&mask('deck_ramp')).any(),k
assert not np.any(a['cut_fill'][mask('protected')])
assert np.nanmin(a['deck']-a['terrain'])>15
assert np.nanmax(abs(a['deck']-a['deck_ramp']))<.01
for k in a.files:
    if k not in ('terrain','base','cut_fill'):
        assert np.array_equal(np.isfinite(a[k]),mask(k)),k
cells=[Polygon([p[:2] for p in f['points']]) for f in w.select() if f['kind']=='cell']
assert abs(union_all(cells).area-9000000)<1
adj=Counter(p for g in union_all([c.exterior for c in cells],grid_size=.01).geoms for p in (g.coords[0],g.coords[-1]))
tests['internal_degrees']=dict(Counter(v for p,v in adj.items() if min(*p,3000-p[0],3000-p[1])>1))
tests['features']=dict(Counter(f['kind'] for f in w.select()))
tests['max_grade']=max(abs(b[2]-a[2])/math.dist(a[:2],b[:2]) for f in w.select() if f['kind']=='deck_ramp' for a,b in zip(f['points'],f['points'][1:]))
assert tests['max_grade']<.10
for f in w.select():
    if f['kind']=='deck':
        assert any(q['kind']== 'lift' and q['surface']==f['surface'] for q in w.select())
        assert any(q['kind']=='deck_ramp' and q['surface']==f['surface'] for q in w.select())
b=World.load('sample/sample.citydb')
for x in (3,4):w.generate_tile(x,4)
for x in (4,3):b.generate_tile(x,4)
assert w.entities==b.entities
print(json.dumps(tests,indent=2))
