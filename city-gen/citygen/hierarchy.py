"""Reserve first, then choose a through alignment and branch catchments."""
import math
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely import LineString, Point, MultiPoint, voronoi_polygons, union_all
from .terrain import HUBS
from .topology import cells


def alignment(s, y, turn=0, sign=1, radius=210):
    if not turn:
        return LineString([(0,y),(s,y)])
    # Two opposite circular fillets separated by a tangent.
    angle=math.radians(turn)
    gap=.07*s
    start=(s-2*radius*math.sin(angle)-gap*math.cos(angle))/2
    pts=[(0,y),(start,y)]
    for phase in (1,-1):
        x,b=pts[-1]
        initial=0 if phase==1 else angle
        for t in np.linspace(0,angle,turn+1)[1:]:
            h=initial+phase*t
            pts.append((x+phase*radius*(math.sin(h)-math.sin(initial)),
                        b+sign*phase*radius*(math.cos(initial)-math.cos(h))))
        if phase==1:
            pts.append((pts[-1][0]+gap*math.cos(angle),pts[-1][1]+sign*gap*math.sin(angle)))
    return LineString(pts+[(s,pts[-1][1])])


def highway(w):
    s=w.config.size_m
    hard=w.reserve.union(w.open_space).buffer(52)
    options=[]
    for turn in (0,45,90):
        for sign in ([1] if not turn else [-1,1]):
            for y in np.linspace(.28*s,.72*s,23):
                g=alignment(s,y,turn,sign)
                if g.bounds[1]<.18*s or g.bounds[3]>.82*s or g.intersects(hard):continue
                d=np.linspace(0,g.length,math.ceil(g.length/10)+1)
                raw=np.array([w.z(*g.interpolate(t).coords[0]) for t in d])
                profile=gaussian_filter1d(np.maximum(raw,w.config.water_level+5),7)
                for h in (profile,profile[::-1]):
                    for i in range(1,len(h)):
                        h[i]=max(h[i],h[i-1]-.045*d[1])
                work=np.abs(profile-raw)
                score=work.mean()+.08*work.max()+g.intersection(w.water).length*.005
                score+=abs(g.centroid.y/s-.5)*15+turn/15
                options.append((score,g,d,profile,turn))
        if options and min(q[0] for q in options)<4:break
    if not options:raise ValueError('No through corridor clears protected and open land')
    _,spine,d,profile,turn=min(options,key=lambda q:q[0])
    w.add('alignment','alignment',[(*spine.interpolate(t).coords[0],h) for t,h in zip(d,profile)],turn=turn)
    return spine,lambda x,y:float(np.interp(spine.project(Point(x,y)),d,profile))


def districts(w,spine):
    s=w.config.size_m
    hubs=[]
    branches=[]
    for x,y in HUBS:
        target=Point(x*s,y*s)
        candidates=[]
        for dx in (0,-.05,.05,-.1,.1):
            for dy in (0,.06,-.06,.12,-.12):
                p=Point((x+dx)*s,(y+dy)*s)
                if min(p.x,p.y,s-p.x,s-p.y)<50 or p.distance(w.sensitive)<25:continue
                a=spine.interpolate(spine.project(p))
                if a.distance(p)<85:continue
                line=LineString([a,p])
                if line.distance(w.reserve)<15:continue
                candidates.append((p.distance(target)+line.intersection(w.water).length,line))
        if not candidates:continue
        line=min(candidates,key=lambda t:t[0])[1]
        branches.append(line)
        hubs.append(line.coords[-1])
    if not hubs:raise ValueError('No eligible branch sites')
    def district(x,y):
        return min(range(len(hubs)),key=lambda i:math.dist(hubs[i],(x,y)))
    c=w.config
    if c.layout!='hybrid':return hubs,branches,district,cells(c)
    # Group fitted cells by branch. Retessellate selected catchments while
    # keeping their outer seams fixed for the neighboring quad districts.
    base=cells(replace(c,layout='quad'))
    mesh=[]
    for i in range(len(hubs)):
        group=[p for p,_ in base if district(*p.centroid.coords[0])==i]
        if i not in (2,3) or len(group)<3:
            mesh.extend((p,'quad') for p in group)
            continue
        area=union_all(group)
        diagram=voronoi_polygons(MultiPoint([p.centroid for p in group]),extend_to=area)
        for p in diagram.geoms:
            clipped=p.intersection(area)
            for g in getattr(clipped,'geoms',[clipped]):
                if g.geom_type=='Polygon' and g.area>0:mesh.append((g,'voronoi'))
    return hubs,branches,district,mesh


def access_nodes(w):
    allowed=set()
    minor=set()
    for f in w.select():
        if f['kind']!='road':continue
        group=minor if f['road_class']=='minor' else allowed
        group.update([tuple(f['points'][0]),tuple(f['points'][-1])])
    return sorted(allowed-minor)
