"""Highway access, shared elevated trunk and podium loading streets."""
import math
import numpy as np
from shapely import LineString, Polygon, Point, union_all


def connect(w, spine, routes):
    roads=[f for f in w.select() if f['kind']=='road' and not f['oneway']]
    from .hierarchy import access_nodes
    nodes=access_nodes(w)
    highway=sorted({p for f in roads if f['road_class']=='highway' for p in (f['points'][0],f['points'][-1])})
    if not highway:
        raise ValueError('No usable highway connections')
    decks=[f for f in w.select() if f['kind']=='deck' and not f['step']]
    # The elevated alignment follows the surface highway between actual junctions.
    length=spine.length
    ends=[min(highway,key=lambda p:abs(p[0]-x)) for x in (0,w.config.size_m)]
    datum=max([w.z(*p[:2]) for p in highway]+[f['elevation']-8 for f in decks])+11
    trunk=[]
    for t in np.linspace(0,1,161):
        x,y=spine.interpolate(t,normalized=True).coords[0]
        a=ends[int(t>.5)]
        u=min(1,min(t,1-t)*length/520)
        h=a[2]+(datum-a[2])*u*u*(3-2*u)
        trunk.append((x,y,h))
    trunk[0],trunk[-1]=ends
    for i in range(0,160,5):
        w.add(f'sky:{i}','skyway',trunk[i:i+6],'drive',14,host='highway')
    # Cross above the intercity skyway with independent ground approaches.
    for j,route in enumerate(routes):
        points=[p for f in roads if f['road_class']=='local_highway'
                for p in (f['points'][0],f['points'][-1]) if route.distance(Point(p))<.03]
        start,end=min(points,key=lambda p:p[1]),max(points,key=lambda p:p[1])
        top=max(datum+9,max(p[2] for p in points)+12)
        path=[]
        for t in np.linspace(0,1,161):
            x,y=route.interpolate(t,normalized=True).coords[0]
            u=min(1,min(t,1-t)*route.length/min(650,.35*route.length))
            h=(start if t<.5 else end)[2]
            path.append((x,y,h+(top-h)*u*u*(3-2*u)))
        path[0],path[-1]=start,end
        for i in range(0,160,5):
            w.add(f'local_sky:{j}:{i}','skyway',path[i:i+6],'drive',11,host='local_highway')
    if w.config.platform_cells:
        from .skybridges import skybridges
        skybridges(w,decks)
    spans=[LineString(f['points']) for f in w.select() if f.get('hosts')]
    for f in decks:
        i=f['site']
        x,y=f['center']
        co,si=math.cos(f['angle']),math.sin(f['angle'])
        def xy(u,v):
            return x+co*u-si*v,y+si*u+co*v
        def ground(u,v):
            q=xy(u,v)
            return (*q,w.z(*q))
        L=f['half_length']
        wings=[g for g in w.select() if g['kind']=='support' and g['site']==i]
        footprint=union_all([Polygon(g['points']) for g in wings])
        # Choose the transverse offset giving the longest sheltered loading street.
        def axis(v):return LineString([xy(-L,v),xy(L,v)])
        v=max(np.linspace(-.75*f['half_width'],-.32*f['half_width'],12),
              key=lambda d:axis(d).intersection(footprint).length)
        lengths={-1:L,1:L}
        if f.get('source_cells'):
            shape=Polygon(f['points'])
            options=[]
            for offset in np.linspace(-.75*f['half_width'],-16,24):
                chord=axis(offset).intersection(shape)
                if chord.geom_type!='LineString' or chord.distance(Point(xy(0,offset)))>.01:continue
                options.append((chord.intersection(footprint).length,offset,chord))
            _,v,chord=max(options,key=lambda item:item[0])
            lengths={sign:math.dist(xy(0,v),p[:2]) for sign,p in zip((-1,1),(chord.coords[0],chord.coords[-1]))}
        corridor=axis(v).buffer(5,cap_style='flat')
        for g in wings:
            shape=Polygon(g['points'])
            if not shape.intersects(corridor):continue
            g['passage_height']=max(w.z(*p) for p in axis(v).segmentize(8).coords)+5.5
            g['passage']=list(corridor.exterior.coords)
        hub=w.entities[f'upper:{i}:1']['points'][1]
        for sign in (-1,1):
            end=ground(sign*lengths[sign],v)
            outer=[p for p in nodes if ((p[0]-end[0])*co+(p[1]-end[1])*si)*sign>5]
            tip=next((p for p in sorted(outer,key=lambda p:math.dist(p,end)) if LineString([end,p]).distance(w.sensitive)>6),None)
            if tip is None:raise ValueError('No protected-land-safe loading street approach')
            path=[ground(u,v) for u in np.linspace(0,sign*lengths[sign],23)]+[tip]
            w.add(f'service:{i}:{sign}','service',path,'drive',7,site=i)
        base=ground(0,v)
        w.add(f'freight:{i}','vehicle_lift',[base,(*base[:2],hub[2]),hub],'drive',5,site=i)
        # Join a deck end to the elevated trunk with a tangent merge.
        choices=[]
        tips=[(w.entities[f'upper:{i}:{sign}']['points'][0],sign*np.array([co,si,0]))
              for sign in (-1,1)]
        if f.get('source_cells'):
            import networkx as nx
            roof=nx.Graph()
            for street in w.select():
                if street['kind']=='upper_street' and street['surface']==i:
                    roof.add_edge(tuple(street['points'][0]),tuple(street['points'][-1]))
            tips=[]
            for p,degree in roof.degree:
                if degree!=1:continue
                direction=np.subtract(p,next(iter(roof[p])))
                tips.append((p,direction/np.linalg.norm(direction)))
        for p,direction in tips:
            for j in range(30,135,5):
                q=trunk[j]
                d=math.dist(p[:2],q[:2])
                sign=1 if q[0]>p[0] else -1
                if abs(q[0]-p[0])<80 or d<18*abs(p[2]-q[2]):continue
                if np.dot(direction,np.subtract(q,p))<.18*d:continue
                a,b=np.array(p),np.array(q)
                c=a+d*.34*direction
                tangent=np.subtract(trunk[j+1],trunk[j-1])
                e=b-sign*d*.33*tangent/np.linalg.norm(tangent)
                pts=[(1-t)**3*a+3*t*(1-t)**2*c+3*t*t*(1-t)*e+t**3*b for t in np.linspace(0,1,51)]
                curve=LineString(pts)
                if curve.distance(w.reserve)<8:continue
                if f.get('source_cells') and curve.intersection(Polygon(f['points'])).length>24:continue
                if any(LineString(pts).distance(Polygon(g['points']))<9 for g in decks if g['site']!=i):continue
                if any(LineString(pts).distance(span)<10 for span in spans):continue
                choices.append((d,pts))
        if choices:
            best=min(choices,key=lambda a:a[0])[1]
            w.add(f'branch:{i}','sky_link',best,'drive',9,site=i)
            if f.get('source_cells'):spans.append(LineString(best))
