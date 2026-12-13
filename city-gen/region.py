"""Independent regional planning raster, with terrain-cost intercity routing."""
import argparse,math,json
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd
import networkx as nx
from citygen import World,WorldConfig
from citygen.raster import font
from citygen.topology import cells
from citygen.terrain import prepare
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--seed',type=int,default=55)
p.add_argument('--size',type=int,default=64000)
p.add_argument('--coverage',type=float,default=.88)
p.add_argument('--central-share',type=float,default=.5)
p.add_argument('--merge-distance',type=float,default=3500)
p.add_argument('--centers',default='[[0.5,0.5],[0.535,0.516],[0.355,0.412],[0.64,0.59]]')
p.add_argument('--out',default='region')
a=p.parse_args()
out=Path(a.out)
out.mkdir(parents=True,exist_ok=True)
n=1536
s=a.size
w=World.create(WorldConfig(seed=a.seed,size_m=s,relief=290,water_level=-98,cells=18,poles=16))
prepare(w)
r=s/n
terrain=nd.zoom(w.terrain,n/641)
base=nd.zoom(w.base,n/641)
wet=terrain<=w.config.water_level
steep=np.hypot(*np.gradient(base,r))>.13
eligible=~(wet|steep|(base>290))
dry=nd.distance_transform_edt(eligible)
y,x=np.ogrid[:n,:n]
points=np.asarray(json.loads(a.centers))
clusters=nx.Graph()
clusters.add_nodes_from(range(len(points)))
for i,t in enumerate(points):
    for j,q in enumerate(points[:i]):
        if math.dist(q,t)*s<a.merge_distance:clusters.add_edge(i,j)
sites=[points[sorted(c)].mean(axis=0) for c in nx.connected_components(clusters)]
count=len(sites)
sites.extend([(.28,.82),(.71,.84),(.85,.25),(.1,.22)])
sites.extend([(.38,.69),(.64,.70),(.72,.38),(.29,.31)])
anchors=[]
for u,v in sites:
    d=(x-n*u)**2+(y-n*(1-v))**2
    j,i=map(int,np.unravel_index(np.where(dry>10,d,np.inf).argmin(),d.shape))
    anchors.append((i,j))
def nearest(hubs):
    f=np.ones((n,n),bool)
    for i,j in hubs:f[j,i]=False
    return nd.distance_transform_edt(f)
center=nearest(anchors[:count])
outer=nearest(anchors[count:count+4])
town=nearest(anchors[count+4:])
score=np.minimum(np.minimum(center*.83,outer),town*1.26)+np.abs(base)*.36
built=eligible&(score<=np.quantile(score[eligible],a.coverage))
ratio=center/(np.minimum(outer,town*1.26)+1)
core=built&(ratio<=np.quantile(ratio[built],a.central_share))
tiers=np.where(core,1,np.where(built,np.where(outer<town*1.26,2,3),0))
Image.fromarray(tiers.astype('uint8')).save(out/'zones.png')
mesh=Image.new('I',(n,n))
pen=ImageDraw.Draw(mesh)
polys=cells(w.config)
angles=[0]
for j,(g,k) in enumerate(polys,1):
    coords=[(a/r,n-b/r) for a,b in g.exterior.coords]
    pen.polygon(coords,fill=j)
    u,v=max(zip(coords,coords[1:]),key=lambda pair:math.dist(*pair))
    angles.append(math.atan2(v[1]-u[1],v[0]-u[0]))
labels=np.array(mesh)
q=np.array(angles)[labels]
pitch=np.choose(tiers,[1,5,7,10])
grid=(((x*np.cos(q)+y*np.sin(q))%pitch<1)|((x*np.sin(q)-y*np.cos(q))%pitch<1))&built
edges=(labels!=nd.minimum_filter(labels,3))&built
# Route a ring around the city and radial links through intermediate towns.
coarse=nx.grid_2d_graph(128,128)
for u,v in list(coarse.nodes):
    for t in (-1,1):
        if (u+1,v+t) in coarse:coarse.add_edge((u,v),(u+1,v+t))
def cell(p):return p[0]//12,p[1]//12
def cost(p):
    i,j=p
    return 1+wet[j*12,i*12]*6+steep[j*12,i*12]*4+3*(min(i,j,127-i,127-j)<9)
for b,c in coarse.edges:
    coarse[b][c]['length']=math.dist(b,c)*(cost(b)+cost(c))
    coarse[b][c]['bypass']=coarse[b][c]['length']*(1+6*max(0,1-center[12*b[1],12*b[0]]/275))
routes=Image.new('L',(n,n))
pen=ImageDraw.Draw(routes)
rng=np.random.default_rng(a.seed)
for i in range(4):
    for b,c,k in [(0,count+4+i,1),(count+i+4,count+i,1),(count+i,count+(i+1)%4,2),(count+i+4,count+(i+1)%4,2)]:
        route=nx.shortest_path(coarse,cell(anchors[b]),cell(anchors[c]),weight='bypass' if k==2 else 'length')
        coords=[anchors[b]]+[(12*u+6,12*v+6) for u,v in route]+[anchors[c]]
        curve=nd.gaussian_filter1d(np.array(coords,float),1.65,axis=0,mode='nearest')
        curve[0],curve[-1]=coords[0],coords[-1]
        pen.line(list(map(tuple,curve)),k,4,joint='curve')
        for u,v in curve[4:-4:5].astype(int):
            if not built[v,u] and eligible[v,u]:
                radius=rng.integers(7,17)
                sl=np.s_[max(0,v-radius):v+radius,max(0,u-radius):u+radius]
                grid[sl]|=eligible[sl]&((x[:,sl[1]]%6==0)|(y[sl[0]]%6==0))
for i in range(1,count):pen.line([anchors[0],anchors[i]],1,5)
high=np.array(routes)
roads=grid|edges|(high>0)
bridge=(high>0)&wet
for k,m in [('roads',roads),('water',wet),('bridge',bridge),('bypass',high==2)]:
    Image.fromarray(m.astype('uint8')*255).save(out/(k+'.png'))
np.savez_compressed(out/'region.npz',terrain=terrain.astype('f'),roads=np.where(roads,np.maximum(terrain,w.config.water_level+6),np.nan).astype('f'),zones=tiers.astype('uint8'))
rgb=np.array([[35,49,56],[29,103,108],[81,85,131],[138,87,58]])[tiers]
rgb[grid]+=32
rgb[edges]=[191,192,164]
rgb[wet]=[18,57,88]
rgb[high==1]=[255,226,158]
rgb[high==2]=[116,247,205]
img=Image.fromarray(rgb.astype('uint8'))
pen=ImageDraw.Draw(img)
for i,(x0,y0) in enumerate(anchors):
    name=f'Core {i+1}' if i<count else (f'Outer {i-count+1}' if i<count+4 else f'Town {i-count-3}')
    pen.ellipse((x0-8,y0-8,x0+8,y0+8),fill='white')
    pen.text((x0,y0-15),name,anchor='mb',font=font(26,True),fill='white',stroke_width=4,stroke_fill='#102538')
img.save(out/'regional.png')
(out/'stats.json').write_text(json.dumps(dict(anchors_px=anchors,cores=count,developed_km2=float(built.sum()*r*r/1e6),
                central_share=float(core.sum()/built.sum()),m_per_pixel=r),indent=2))
