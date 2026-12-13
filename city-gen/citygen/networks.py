import math
import networkx as nx

def transit(w,grid,n):
    s=w.config.size_m
    graph=w.graph()
    main=max(nx.weakly_connected_components(graph),key=len)
    def near(x,y):return min(main,key=lambda p:math.dist(p[:2],(x,y)))
    for i,p in enumerate(sorted(main)):
        if len(graph[p])>=3:w.add(f'node:{i}','junction',[p],arms=len(graph[p]))
    for i in range(2 if w.config.underground_levels else 0):
        def rail(t):
            # Follow the main corridor through the center, diverging into
            # independent northern and southern catchments at the outer arcs.
            x=s*(.5+.32*math.cos(t))
            y=grid.interpolate(x/grid.bounds[2],normalized=True).y
            return (x,y+s*((i-.5)*.23+.22*math.sin(t)),-w.config.relief-24-i*10)
        for j in range(12):
            pts=[rail(math.tau*(j+t/10)/12) for t in range(11)]
            w.add(f'metro:{i}:{j}','metro',pts,'train',6)
            a=pts[0]
            w.add(f'station:{i}:{j}','station',[a],width=10)
            w.add(f'link:{i}:{j}','station_access',[near(*a[:2]),a],'walk',2)
    # Shift the whole regional corridor inland until the track clears reserves.
    from shapely import LineString
    def track(t,offset):
        return s*(.985-offset-.11*math.sin(math.pi*t)**2),s*t
    for step in range(35):
        offset=.025*step
        path=LineString([track(t/120,offset) for t in range(121)])
        if w.reserve.is_empty or path.distance(w.reserve)>15:break
    else:
        offset=None
    def regional(t):
        x,y=track(t,offset)
        u=min(1,max(0,(t-.09)/.3))
        return x,y,w.z(x,y)+16*u*u*(3-2*u)
    for j in range(12 if offset is not None else 0):
        pts=[regional((j+k/10)/12) for k in range(11)]
        w.add(f'regional:{j}','regional_train',pts,'train',6)
        if j in (1,6,10):
            w.add(f'halt:{j}','station',[pts[0]],width=10)
            w.add(f'halt_link:{j}','station_access',[near(*pts[0][:2]),pts[0]],'walk',2)
    a=near(.21*s,.31*s)
    for i,k in enumerate(w.route(a,near(.78*s,.72*s))):
        p=w.entities[k]['points']
        if p[0]!=a:p=p[::-1]
        w.add(f'tram:{i}','tram',p,'tram',2.7,host=k)
        if i%4==0:w.add(f'stop:{i}','tram_stop',[a],width=3)
        a=p[-1]
    if w.config.underground_levels:
        for j in range(6):
            y=s*(.14+.14*j)
            p=(s*.49,y,-w.config.relief-6-j*.6)
            if j:w.add(f'trunk:{j}','collector',[last,p],'walk',4)
            last=p
            q=(s*(.25 if j%2 else .7),y-.05*s,p[2]+.5)
            w.add(f'branch:{j}','sewer',[q,p],'walk',3)
            w.add(f'manhole:{j}','chamber',[p],width=5)
            b=near(*q[:2])
            foot=(*b[:2],q[2])
            w.add(f'shaft:{j}','shaft',[b,foot],'walk',2)
            w.add(f'access:{j}','access_tunnel',[foot,q],'walk',3)
            w.add(f'pipe:{j}','feeder',[(q[0],q[1]-80,q[2]+1),q],width=.6)


def cross_city_train(w,xy,ends,half,z,site):
    """One continuous track, with a level station inside a reserved gallery."""
    import numpy as np
    from shapely import LineString
    rail_z=z-9
    def ease(u):
        t=min(1,max(0,u))
        return t*t*(3-2*t)
    west,east=ends
    # Prefer a viaduct over open water, with the tunnel portal on the dry side.
    if LineString([xy(-west,0),xy(-half,0)]).intersection(w.water).length > LineString([xy(east,0),xy(half,0)]).intersection(w.water).length:
        original=xy
        xy=lambda u,v:original(-u,v)
        west,east=east,west
    # Match the local terrain at the at-grade stop, then climb to the gallery.
    stop=-(west+half)/2
    ground=w.z(*xy(stop,0))
    buried=min(ground-14,w.z(*xy(-west,0))-10)
    spans=[(-west,stop-45,buried,ground,'tunnel'),
           (stop-45,stop,ground,ground,'surface'),(stop,stop+45,ground,ground,'surface'),
           (stop+45,-half,ground,rail_z,'approach'),
           (-half,0,rail_z,rail_z,'gallery'),(0,half,rail_z,rail_z,'gallery'),
           (half,east,rail_z,max(rail_z,w.z(*xy(east,0))+14),'viaduct')]
    path=[]
    for i,(a,b,h1,h2,kind) in enumerate(spans):
        pts=[(*xy(u,0),h1+(h2-h1)*ease((u-a)/(b-a))) for u in np.linspace(a,b,int((b-a)/8)+2)]
        w.add('express:'+str(i),'express',pts,'train',6,structure=kind,site=site)
        path+=pts
    for k,p in enumerate([w.entities['express:2']['points'][0],w.entities['express:5']['points'][0]]):
        w.add(f'interchange:{k}','station',[p],width=10,site=site)
        node=min(w.graph(),key=lambda q:math.dist(q,p))
        if k:node=w.entities[f'upper:{site}:1']['points'][-1]
        w.add(f'concourse:{k}','station_access',[p,node],'walk',2)
    return LineString(path)


def viaducts(w, forbidden):
    """Place short bridge bents where raised approaches clear ground traffic."""
    from shapely import LineString, Point
    import numpy as np

    routes=[f for f in w.select() if f['kind'] in ('express','deck_ramp','regional_train','skyway','sky_link')]
    for route in routes:
        line=LineString(route['points'])
        distance=0
        for i,d in enumerate(np.arange(9,line.length-6,4)):
            if d-distance<26:continue
            x,y,z=line.interpolate(d).coords[0]
            ground=w.z(x,y)
            if z-ground<5 or forbidden.distance(Point(x,y))<3:
                continue
            w.add(f"bent:{route['id']}:{i}",'bent',[(x,y,ground),(x,y,z-1)],
                  width=3.5,host=route['id'])
            distance=d
