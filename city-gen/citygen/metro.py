"""Open metro corridors serving street junctions, populated blocks and interchanges."""
import math
import numpy as np
from scipy.spatial import cKDTree
from shapely import Point


def curves(stops):
    """Straight platform approaches with tangent cubic segments between them."""
    coords=np.asarray(stops,dtype=float)[:,:2]
    runs=np.diff(coords,axis=0)
    lengths=np.linalg.norm(runs,axis=1)
    dirs=runs/lengths[:,None]
    tangents=np.vstack((dirs[0],dirs[:-1]+dirs[1:],dirs[-1]))
    tangents/=np.linalg.norm(tangents,axis=1)[:,None]
    for i,d in enumerate(lengths):
        pad=min(38,d*.09)
        p,q=coords[i:i+2]
        u,v=tangents[i:i+2]
        a,b=p+pad*u,q-pad*v
        c,e=a+.31*d*u,b-.31*d*v
        path=[stops[i]]
        for t in np.linspace(0,1,max(12,math.ceil(d/12))):
            xy=(1-t)**3*a+3*t*(1-t)**2*c+3*t*t*(1-t)*e+t**3*b
            path.append((*xy,stops[i][2]))
        yield path+[stops[i+1]]


def metro(w):
    if not w.config.underground_levels:return
    s=w.config.size_m
    # Count occupied parcels in a walking catchment. Tower pads have more riders.
    demand=[]
    candidates=set()
    transfers=[]
    for f in w.select():
        if f['kind']=='plot' and f.get('occupied',True):
            a,b,c,d=f['bounds']
            demand.extend([((a+c)/2,(b+d)/2)]*(8 if f['surface'] else 1))
        if f['kind']=='road' and f['road_class'] in ('district_main','frontage','local_highway'):
            candidates.update((tuple(f['points'][0]),tuple(f['points'][-1])))
        if f['kind']=='station':transfers.append(tuple(f['points'][0]))
    streets=sorted(candidates)
    nodes=[p for p in streets+transfers if Point(p).distance(w.sensitive)>12]
    if len(nodes)<4:return
    xy=np.asarray(nodes)[:,:2]
    density=cKDTree(demand or [(s/2,s/2)]).query_ball_point(xy,min(320,s*.1),return_length=True)
    benefit=np.minimum(density,100)*.0011
    benefit+=np.array([.115 if p in transfers else 0 for p in nodes])
    def choose(target,avoid,axis=None,sign=1):
        distance=np.linalg.norm(xy/s-np.array(target),axis=1)
        ok=distance<.19
        for p in avoid:
            ok &= np.linalg.norm(xy-p[:2],axis=1)>min(350,s*.11)
        if axis is not None:
            ok &= (xy[:,axis]-avoid[-1][axis])*sign>.075*s
        if not ok.any():return None
        return nodes[np.argmin(np.where(ok,distance-benefit,np.inf))]

    hub=choose((w.config.core_x,w.config.core_y),[]) or min(nodes,key=lambda p:math.dist(p[:2],(s/2,s/2)))
    lines=[]
    # The targets define search areas. Actual stops must be on a street or rail stop.
    for i,(negative,positive) in enumerate([
            ([(.35,.46),(.19,.42),(.055,.32)],[(.68,.51),(.83,.59),(.95,.69)]),
            ([(.56,.34),(.48,.19),(.34,.06)],[(.48,.75),(.39,.93)])]):
        arms=[]
        for sign,targets in zip((-1,1),(negative,positive)):
            arm=[hub]
            for target in targets:
                p=choose(target,arm,i,sign)
                if p:arm.append(p)
            arms.append(arm)
        lines.append(arms[0][:0:-1]+arms[1])

    platforms={}
    def emit(i,anchors,branch=False):
        depth=-w.config.relief-24-i*10
        stops=[(*p[:2],depth) for p in anchors]
        key=f'{i}:spur' if branch else str(i)
        for j,pts in enumerate(curves(stops)):
            w.add(f'metro:{key}:{j}','metro',pts,'train',6,line=i,branch=branch)
        for j,(p,q) in enumerate(zip(anchors,stops)):
            if branch and j==0:continue
            transfer=p in transfers or p==hub
            w.add(f'station:{key}:{j}','station',[q],width=14 if transfer else 10,
                  interchange=transfer,terminal=j in (0,len(stops)-1),line=i)
            w.add(f'link:{key}:{j}','station_access',[p,q],'walk',2)
            if p in platforms:
                w.add(f'transfer:{key}:{j}','station_access',[platforms[p],q],'walk',4)
            platforms[p]=q
    for i,route in enumerate(lines):
        if len(route)>1:emit(i,route)
    # A branch shares a physical station with the trunk at the same depth.
    east=lines[0][lines[0].index(hub)+1:]
    if len(east)>=2:
        junction=east[0]
        spur=[junction]
        for target in ((.79,.35),(.9,.19)):
            q=choose(target,lines[0]+lines[1]+spur,0)
            if q and q[1]<spur[-1][1]-.06*s:spur.append(q)
        if len(spur)>1:emit(0,spur,True)
