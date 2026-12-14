"""Connect rooftop street ends via the underlying primary street network."""
import math
import networkx as nx
import numpy as np
from shapely import LineString, Polygon, Point, union_all


def rounded(path):
    # Cut back corners by at most 38 m to keep the span over its road.
    path=list(LineString(path).simplify(4).coords)
    for _ in range(3):
        result=[path[0]]
        for p,q in zip(path,path[1:]):
            t=min(.25,38/max(.01,math.dist(p,q)))
            for u in (t,1-t):
                result.append(tuple(a+u*(b-a) for a,b in zip(p,q)))
        path=result+[path[-1]]
    return LineString(path).segmentize(10)


def skybridges(w,decks):
    if len(decks)<2:return
    footprints={d['site']:Polygon(d['points']) for d in decks}
    avoid=union_all(list(footprints.values())).buffer(-1)
    network=nx.Graph()
    rooftops=nx.Graph()
    for f in w.select():
        p=f['points']
        if f['kind']=='upper_street':
            rooftops.add_edge(tuple(p[0]),tuple(p[-1]),site=f['surface'])
        if f['kind']!='road' or f['road_class']=='minor':continue
        line=LineString(p)
        if line.intersects(avoid):continue
        network.add_edge(tuple(p[0][:2]),tuple(p[-1][:2]),road=f['id'],weight=line.length)
    if not network:return
    anchors={i:[] for i in footprints}
    for tip,degree in rooftops.degree:
        if degree!=1:continue
        prev=next(iter(rooftops[tip]))
        site=rooftops[tip][prev]['site']
        direction=np.subtract(tip[:2],prev[:2])
        direction/=np.linalg.norm(direction)
        for node in sorted(network,key=lambda p:math.dist(p,tip[:2]))[:8]:
            dist=math.dist(tip[:2],node)
            if dist>145:break
            if np.dot(direction,np.subtract(node,tip[:2]))<.3*dist:continue
            anchors[site].append((tip,node,dist))
    options=[]
    for i,starts in anchors.items():
        for p,start,d in starts:
            costs,paths=nx.single_source_dijkstra(network,start,cutoff=1600)
            for j,ends in anchors.items():
                if i>=j:continue
                for q,end,e in ends:
                    if end not in paths or costs[end]<max(60,.65*(d+e)):continue
                    length=d+costs[end]+e
                    if length<17*abs(p[2]-q[2]) or length>2.2*math.dist(p,q):continue
                    options.append((length+d+e,i,j,p,q,paths[end]))
    obstacles=[LineString(f['points']) for f in w.select()
               if f['kind'] in ('skyway','sky_link','deck_ramp','regional_train','express')]
    from shapely import STRtree,get_parts
    tree=STRtree(obstacles)
    def profile(route):
        lifts=[]
        for k in tree.query(route,predicate='intersects'):
            obstacle=obstacles[k]
            for hit in get_parts(route.intersection(obstacle)):
                if hit.geom_type!='Point':return []
                if any(math.dist(a,b)<.01 and math.dist(hit.coords[0][:2],a[:2])<.01
                       for a in (route.coords[0],route.coords[-1])
                       for b in (obstacle.coords[0],obstacle.coords[-1])):continue
                h=route.interpolate(route.project(hit)).z
                other=obstacle.interpolate(obstacle.project(hit)).z
                if abs(h-other)<7:lifts.append((route.project(hit),other+9))
        pts=list(route.coords)
        if not lifts:return pts
        # Rise over a conflicting crossing if both fixed landings allow it.
        dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.array(pts)[:,:2],axis=0),axis=1))]
        z=np.array(pts)[:,2]
        for station,height in lifts:
            z=np.maximum(z,height-.08*np.abs(dist-station))
        if z[0]>pts[0][2]+.001 or z[-1]>pts[-1][2]+.001:return []
        for k in tree.query(route,predicate='intersects'):
            obstacle=obstacles[k]
            for hit in get_parts(route.intersection(obstacle)):
                t=route.project(hit)
                if .01<t<route.length-.01 and abs(np.interp(t,dist,z)-obstacle.interpolate(obstacle.project(hit)).z)<7:return []
        return [(x,y,h) for (x,y,_),h in zip(pts,z)]
    connected=nx.Graph()
    used=set()
    spans=[]
    for _,i,j,p,q,path in sorted(options):
        if p in used or q in used:continue
        if i in connected and j in connected and nx.has_path(connected,i,j):continue
        line=rounded([p[:2],*path,q[:2]])
        if not line.is_simple or line.distance(w.reserve)<10 or line.intersects(avoid):continue
        if line.length<17*abs(p[2]-q[2]) or any(line.distance(g)<12 for g in spans):continue
        pts=[]
        dist=0
        for x,y in line.coords:
            if pts:dist+=math.dist(pts[-1][:2],(x,y))
            u=dist/line.length
            z=p[2]+(q[2]-p[2])*u*u*(3-2*u)
            pts.append((x,y,z))
        if any(z-w.z(x,y)<8 for x,y,z in pts):continue
        pts=profile(LineString(pts))
        if not pts:continue
        hosts=[network[a][b]['road'] for a,b in zip(path,path[1:])]
        w.add(f'span:{i}:{j}','sky_link',pts,'drive',10,site=i,destination=j,hosts=hosts)
        connected.add_edge(i,j)
        spans.append(line)
        used.update([p,q])
