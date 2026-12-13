"""Reserve first, then choose a through alignment and intersection districts."""
import math
from bisect import bisect_right
from shapely.ops import split
from shapely import STRtree
import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely import LineString, Point, MultiPoint, voronoi_polygons, union_all
from .terrain import NAMES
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
                # All three continuous bridge corridors need dry approaches.
                if any(Point(p).distance(w.water)<52 for p in (g.coords[0],g.coords[-1])):continue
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


def local_routes(w,spine):
    """Choose dry cross-town corridors near the desired spacing."""
    c=w.config
    if not 0<=c.local_highways<=5:
        raise ValueError("local_highways must be between 0 and 5")
    s=c.size_m
    routes=[]
    for i in range(c.local_highways):
        target=s*(i+1)/(c.local_highways+1)
        choices=[]
        # Bearing is independent of the intercity highway's bend limits.
        preferred=np.random.default_rng([c.seed,i,31]).choice([-30,-20,-10,0,10,20,30])
        for angle in (-30,-20,-10,0,10,20,30):
            dx=.5*s*math.tan(math.radians(angle))
            for x in np.linspace(.1*s,.9*s,81):
                if x-abs(dx)<60 or x+abs(dx)>s-60:continue
                line=LineString([(x-dx,0),(x+dx,s)])
                if line.distance(w.sensitive)<35 or any(line.distance(g)<300 for g in routes):continue
                hit=line.intersection(spine)
                if hit.is_empty or hit.geom_type!='Point':continue
                if not .35<line.project(hit,normalized=True)<.65:continue
                z=[w.z(x+(2*t-1)*dx,t*s) for t in np.linspace(0,1,61)]
                score=abs(x-target)+12*np.ptp(z)+s*.002*abs(angle-preferred)
                choices.append((score,line))
        if choices:routes.append(min(choices,key=lambda item:item[0])[1])
    return routes


def districts(w,spine,routes,exclusion):
    """Use real through streets at the highway as division points."""
    c=w.config
    base=cells(c)
    edges=union_all([p.exterior for p,_ in base])
    crossings=[line.intersection(spine) for line in routes]
    through=[]
    for g in edges.geoms:
        hit=g.intersection(spine)
        if hit.geom_type!='Point' or hit.is_empty:continue
        if min(hit.x,c.size_m-hit.x)<80 or hit.distance(exclusion)<60:continue
        if any(hit.distance(q)<85 for q in crossings):continue
        # Keep the actual cell edge across both frontage streets.
        if min(Point(p).distance(spine) for p in (g.coords[0],g.coords[-1]))<40:continue
        crossings.append(hit)
        through.append(g.intersection(spine.buffer(40)))
    stations=sorted(spine.project(q) for q in crossings)
    for i,t in enumerate(stations):
        w.add(f'junction:{i}','junction',[spine.interpolate(t).coords[0]],station=t)
    mesh=base
    for axis in [spine,*routes]:
        mesh=[(piece,k) for p,k in mesh for piece in split(p,axis).geoms if piece.area>.01]
    # Group entire faces so dividers continue along fitted streets inland.
    groups={}
    numbers={}
    ids=[]
    for p,k in mesh:
        q=p.representative_point()
        t=spine.project(q)
        contact=p.intersection(spine)
        station=spine.project(contact.interpolate(.5,normalized=True)) if contact.length else t
        key=(bisect_right(stations,station),q.y>spine.interpolate(t).y)
        ids.append(numbers.setdefault(key,len(numbers)))
        groups.setdefault(key,[]).append(p)
    for i,faces in enumerate(groups.values()):
        q=max(faces,key=lambda p:p.difference(exclusion).area).difference(exclusion)
        if q.is_empty:continue
        name=NAMES[i%len(NAMES)]
        if i>=len(NAMES):name+=f' {1+i//len(NAMES)}'
        w.add(f'hub:{i}','district',[q.representative_point().coords[0]],name=name,district=i)
    tree=STRtree([p for p,k in mesh])
    def district(x,y):
        return ids[tree.nearest(Point(x,y))]
    return edges,through,district,mesh


def access_nodes(w):
    allowed=set()
    minor=set()
    for f in w.select():
        if f['kind']!='road':continue
        group=minor if f['road_class']=='minor' else allowed
        group.update([tuple(f['points'][0]),tuple(f['points'][-1])])
    return sorted(allowed-minor)
