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
if __import__('pathlib').Path('sample/scene.json').exists():
    scene=json.load(open('sample/scene.json'))
    assert {f['id'] for f in scene}.issuperset(w.entities)
for k in ('road','water','protected','building','deck_ramp','regional_train','express'):
    assert not (mask(k)&mask('support')).any(),k
for k in ('lot','building','upper_building'):
    assert not (mask(k)&mask('deck_ramp')).any(),k
assert not np.any(a['cut_fill'][mask('protected')])
assert np.nanmin(a['deck']-a['terrain'])>15
assert np.nanmax(abs(a['deck']-a['deck_ramp']))<.01
for k in a.files:
    if k not in ('terrain','base','cut_fill'):
        assert np.array_equal(np.isfinite(a[k]),mask(k)),k
# Reconstruct the land divisions independently of any cell layout.
from citygen.terrain import prepare,reserve_mask,reserve_shape
from citygen.hierarchy import highway,local_routes
from citygen.divisions import divisions
probe=World.create(w.config)
prepare(probe)
from shapely import get_parts,box
probe.reserve=union_all([reserve_shape(g,w.config.reserve_blend) for g in get_parts(probe.reserve)])
probe.sensitive=probe.water.union(probe.reserve)
axis,_=highway(probe)
routes=local_routes(probe,axis)
faces=divisions(w.config.size_m,axis,routes,probe.sensitive.buffer(24).buffer(-3).simplify(2))
cells=[]
for f in w.select():
    if f['kind']!='cell':continue
    cell=Polygon([p[:2] for p in f['points']],f.get('holes',[]))
    assert faces[f['district']].buffer(.03).covers(cell),f['id']
    cells.append(cell)
assert union_all(faces).symmetric_difference(union_all(cells)).area<250
assert len(faces)==sum(f['kind']=='district' for f in w.select())
adj=Counter(p for g in union_all([c.exterior for c in cells],grid_size=.01).geoms for p in (g.coords[0],g.coords[-1]))
tests['internal_degrees']=dict(Counter(v for p,v in adj.items() if min(*p,3000-p[0],3000-p[1])>1))
tests['features']=dict(Counter(f['kind'] for f in w.select()))
tests['max_grade']=max(abs(b[2]-a[2])/math.dist(a[:2],b[:2]) for f in w.select() if f['kind']=='deck_ramp' for a,b in zip(f['points'],f['points'][1:]))
assert tests['max_grade']<.10
for f in w.select():
    if f['kind']=='deck':
        assert any(q['kind']== 'lift' and q['surface']==f['surface'] for q in w.select())
        assert any(q['kind']=='deck_ramp' and q['surface']==f['surface'] for q in w.select())
# Geometric screens, not structural analysis. All tall pads must sit on
# bearing buildings. A slab may span a street but cannot extend arbitrarily.
def footprint(f):
    return Polygon([p[:2] for p in f['points']])

sites={f['site'] for f in w.select() if f['kind']=='deck'}
assert 1<=len(sites)<=w.config.sites
for site in sites:
    slabs=[f for f in w.select() if f['kind']=='deck' and f['site']==site]
    assert len(set(f['elevation'] for f in slabs))==2
    wings=[f for f in w.select() if f['kind']=='support' and f['site']==site]
    deck=union_all([footprint(f) for f in slabs])
    bearing=union_all([footprint(f) for f in wings])
    assert bearing.area/deck.area>=w.config.min_bearing
    assert bearing.buffer(w.config.max_reach).covers(deck)
    for wing in wings:
        assert any(footprint(f).buffer(.001).covers(footprint(wing)) and
                   abs(f['elevation']-f['thickness']-wing['roof'])<.001 for f in slabs)
for f in w.select():
    if f['kind']=='building' and f['surface']:
        wing=w.entities[f['foundation']]
        assert footprint(wing).covers(footprint(f))
        assert abs(f['points'][0][2]-wing['roof']-2)<.001
assert not (mask('upper_street') & mask('upper_building')).any()
assert not (mask('support') & ~mask('deck')).any()
gallery=mask('express') & mask('deck')
assert gallery.any()
assert (a['deck'][gallery]-a['express'][gallery]>=8.9).all()
segments=sorted([f for f in w.select() if f['kind']=='express'],key=lambda f:f['id'])
assert {'gallery','surface','viaduct','tunnel'}<={f['structure'] for f in segments}
assert w.route(segments[0]['points'][0],segments[-1]['points'][-1],'train')
assert segments[0]['points'][0][2]<w.z(*segments[0]['points'][0][:2])
plots=[f for f in w.select() if f['kind']=='plot' and not f['surface']]
inner=[f for f in plots if f['core_distance']<.4]
outer=[f for f in plots if f['core_distance']>=.8]
assert np.mean([p['occupied'] for p in inner])>np.mean([p['occupied'] for p in outer])
assert np.median([footprint(f).area for f in outer])>np.median([footprint(f).area for f in inner])
b=World.load('sample/sample.citydb')
for x in (3,4):w.generate_tile(x,4)
for x in (4,3):b.generate_tile(x,4)
assert w.entities==b.entities
print(json.dumps(tests,indent=2))

# Independent delivery access remains usable even with external deck ramps shut.
drive=w.graph('drive')
for u,v,key in list(drive.edges(keys=True)):
    if w.entities[key]['kind'] in ('deck_ramp','sky_link'):
        drive.remove_edge(u,v,key)
for i in sites:
    hub=tuple(w.entities[f'upper:{i}:1']['points'][1])
    assert f'branch:{i}' in w.entities
    assert len([f for f in w.select() if f['kind']=='deck_ramp' and f['surface']==i])==2
    assert any(f.get('site')==i and 'passage' in f for f in w.select())
    for side in [-1,1]:
        start=tuple(w.entities[f'service:{i}:{side}']['points'][-1])
        assert nx.has_path(drive,start,hub) and nx.has_path(drive,hub,start)
for path in ('ground','skyway','service','metro_a','metro_b','express','site_1_step_0','site_1_step_1'):
    assert Image.open(f'sample/levels/{path}.png').size==a['terrain'].shape

from citygen.hierarchy import access_nodes, alignment
roads=[f for f in w.select() if f['kind']=='road']
allowed=set(access_nodes(w))
minor={tuple(p) for f in roads if f['road_class']=='minor' for p in (f['points'][0],f['points'][-1])}
for f in w.select():
    if f['kind'] in ('deck_ramp','service','lift'):
        ends={tuple(f['points'][0]),tuple(f['points'][-1])}
        assert ends & allowed and not ends & minor, f['id']
reserved=union_all([footprint(f) for f in w.select() if f['kind']=='protected'])
for f in roads:
    assert LineString(f['points']).distance(reserved)>=f['width']/2
trunk=union_all([LineString([p[:2] for p in f['points']]) for f in roads if f['road_class']=='highway'])
assert abs(trunk.length-w.config.size_m)<.1
assert w.entities['alignment']['turn']==0
for turn in (45,90):
    path=alignment(3000,1200,turn)
    diffs=np.diff(np.array(path.coords),axis=0)
    angles=np.degrees(np.arctan2(diffs[:,1],diffs[:,0]))
    assert abs(angles.max()-turn)<.01 and abs(np.diff(angles)).max()<1.01

# Opposed exclusions leave no straight crossing.
from citygen.terrain import prepare,reserve_mask,reserve_shape
from citygen.hierarchy import highway
from shapely import box
blocked=World.create()
prepare(blocked)
blocked.reserve=box(50,0,160,1550).union(box(2840,1450,2950,3000))
route,height=highway(blocked)
assert blocked.entities['alignment']['turn']==45
assert route.distance(blocked.reserve)>52
samples=np.linspace(0,route.length,500)
z=[height(*route.interpolate(t).coords[0]) for t in samples]
assert max(abs(np.diff(z)/np.diff(samples)))<.04501

# Check exported XYZ endpoints, including the two abutments of each bridge.
from shapely import Point
network=nx.Graph()
bridges=nx.Graph()
for f in roads:
    endpoints=tuple(tuple(p) for p in (f['points'][0],f['points'][-1]))
    network.add_edge(*endpoints)
    if f['bridge']:bridges.add_edge(*endpoints)
assert nx.is_connected(network) and bridges.number_of_edges()
rim=union_all([LineString(f['points']) for f in roads if f['road_class']=='boundary'])
water=union_all([footprint(f) for f in w.select() if f['kind']=='water'])
for p,degree in network.degree:
    if degree==1 and Point(p).distance(rim)<1:
        assert min(*p[:2],3000-p[0],3000-p[1])<.01
for component in nx.connected_components(bridges):
    ends=[p for p in component if bridges.degree(p)==1]
    assert len(ends)==2
    assert all(network.degree(p)>=2 and Point(p).distance(water)>0 for p in ends)
for f in w.select():
    if f['kind']=='junction' and 'station' in f:
        assert any(network.degree(p)>=4 and math.dist(f['points'][0][:2],p[:2])<.02 for p in network)
for host in ('highway','local_highway'):
    sky=nx.Graph()
    for f in w.select():
        if f.get('host')==host and f['kind']=='skyway':
            sky.add_edge(tuple(f['points'][0]),tuple(f['points'][-1]))
    assert nx.is_connected(sky)
    assert len(set(sky)&set(network))==2
# Verify the skyway follows the selected bearing.
local=union_all([LineString([p[:2] for p in f['points']]) for f in roads if f['road_class']=='local_highway'])
assert local.hausdorff_distance(routes[0])<.02
for f in w.select():
    if f.get('host')=='local_highway':
        assert all(Point(p).distance(local)<.02 for p in f['points'])
assert all(footprint(f).distance(local)>24.98 for f in w.select() if f['kind']=='deck')

# Check the real street graph after rounding and splitting the approaches.
dividers=union_all([LineString(f['points']) for f in roads
                    if f['road_class'] in ('boundary','frontage','local_highway')])
for p,degree in network.degree:
    if Point(p).distance(dividers)>.03:continue
    if degree==1:
        assert min(*p[:2],3000-p[0],3000-p[1])<.01
    if degree>=3:
        for q in network[p]:
            if network.degree(q)>=3:
                assert math.dist(p[:2],q[:2])>=34.98,(p,q)
stations=sorted(f['station'] for f in w.select() if 'station' in f)
assert len(stations)>len(routes)
assert all(b-a>=179.98 for a,b in zip(stations,stations[1:]))
assert any(f.get('connector') and f['bridge'] for f in roads)


bounds=union_all([footprint(f) for f in w.select() if f['kind']=='protected_bounds'])
assert bounds.buffer(.001).covers(reserved)
assert bounds.symmetric_difference(probe.reserve).area<1
assert not (mask('road') & mask('protected_bounds')).any()
for f in roads:
    assert LineString(f['points']).distance(bounds)>f['width']/2,f['id']
assert all(cell.disjoint(bounds) for cell in cells)

# Ordinary parks no longer become protected parcels.
candidate=np.zeros((100,100),bool)
candidate[:4,5:15]=True
candidate[25:30,25:30]=True
candidate[20:80,50:60]=True
kept=reserve_mask(candidate)
assert kept[1,8] and kept[55,55] and not kept[27,27]
assert not any(f.get('reserved') for f in w.select() if f['kind']=='park')
assert any(g.bounds[2]-g.bounds[0]>500 for g in routes)
shape=Polygon([(0,0),(60,0),(0,100)])
assert reserve_shape(shape,0).equals(shape)
assert reserve_shape(shape,1).equals(shape.envelope)
for fraction in (.1,.35,.7):
    limit=reserve_shape(shape,fraction)
    assert limit.covers(shape) and shape.envelope.covers(limit)
    assert abs(limit.area-(shape.area+fraction*(shape.envelope.area-shape.area)))<.1
for key in ('road','tram','regional_train','express','skyway','deck_ramp','service','sky_link','upper_street'):
    assert not (mask(key)&mask('protected_bounds')).any(),key
