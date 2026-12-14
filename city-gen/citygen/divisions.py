"""Fit streets inside existing road faces, then reconcile their access points."""
from dataclasses import replace
import math

from shapely import LineString, Point, STRtree, box, union_all, get_parts, snap, MultiPoint
from shapely.affinity import rotate, translate
from shapely.ops import polygonize
from .topology import cells
from .terrain import NAMES


def divisions(size, spine, routes, exclusion):
    land=box(0,0,size,size).difference(exclusion.union(spine.buffer(38)))
    lines=union_all([land.boundary,*routes])
    faces=[p for p in polygonize(lines) if p.area>1 and land.contains(p.representative_point())]
    return sorted(faces,key=lambda p:(-p.area,p.centroid.x))


def fit(face,c,index):
    # A local frame, independent seed and pitch for each road-bounded area.
    ring=list(face.minimum_rotated_rectangle.exterior.coords)
    a,b=max(zip(ring,ring[1:]),key=lambda e:math.dist(*e))
    angle=(math.degrees(math.atan2(b[1]-a[1],b[0]-a[0]))+45)%90-45
    origin=face.centroid.coords[0]
    x,y,X,Y=rotate(face,-angle,origin=origin).bounds
    pitch=c.size_m/c.cells*(.95,1.07,.86,1.15)[index%4]
    n=max(2,round(max(X-x,Y-y)/pitch))
    size=max(X-x,Y-y)+.02
    layout=c.layout
    if layout=='hybrid' and n<5:layout='voronoi' if index%3==1 else 'quad'
    config=replace(c,seed=c.seed+1009*(index+1),size_m=size,cells=n,
                   layout=layout,poles=round(c.poles*face.area/c.size_m**2))
    tiles=cells(config)
    def place(g):
        return rotate(translate(g,(X+x-size)/2,(Y+y-size)/2),angle,origin=origin)
    # Transform the shared linework once, preserving identical adjacent vertices.
    frame=box(0,0,size,size)
    inside=union_all([p.exterior for p,k in tiles]).difference(frame.boundary)
    lines=place(inside).intersection(face)
    patches=union_all([place(p) for p,k in tiles if k=='voronoi'])
    return [g for g in get_parts(lines) if g.geom_type=='LineString'],patches


def connect_edges(fitted,borders,corners):
    """Accept separated T junctions or align opposing arms on a common node."""
    ports=[]
    roads=[]
    for i,(face,lines,_) in enumerate(fitted):
        accepted=[]
        for line in sorted(lines,key=lambda g:-g.length):
            ends=list(line.coords)
            new=[]
            for j in (0,-1):
                p=Point(ends[j])
                if p.distance(borders)>.03:continue
                if line.length<55 or p.distance(corners)<75:break
                near=[(p.distance(q),q,k) for q,k in ports if p.distance(q)<70]
                if near:
                    dist,q,k=min(near,key=lambda t:t[0])
                    if k==i or dist>35 or dist>.25*line.length:break
                    ends[j]=q.coords[0]
                else:new.append((p,i))
            else:
                adjusted=LineString(ends)
                if adjusted!=line and (not face.buffer(.03).covers(adjusted)
                        or any(adjusted.crosses(g) for g in lines if g is not line)):continue
                accepted.append(adjusted)
                ports.extend(new)
        roads.append(accepted)
    return roads,[p for p,i in ports]


def links(w,spine,routes,ports,exclusion):
    """Bridge frontage roads at clear stations and join opposite river banks."""
    frame=box(0,0,w.config.size_m,w.config.size_m)
    crossings=[r.intersection(spine) for r in routes]
    connectors=[]
    for p in ports:
        t=spine.project(p)
        center=spine.interpolate(t)
        if abs(p.distance(center)-38)>.04:continue
        if min(t,spine.length-t)<105 or center.distance(exclusion)<100:continue
        if any(center.distance(q)<180 for q in crossings):continue
        # Extend a frontage junction across the median to a clear landing.
        q=Point(2*center.x-p.x,2*center.y-p.y)
        if any(q.distance(other)<70 for other in ports):continue
        if any(q.distance(r)<75 for r in routes):continue
        line=LineString([p,q])
        if abs(q.distance(spine)-38)>.005:continue
        connectors.append(line)
        crossings.append(center)
    for i,q in enumerate(crossings):
        w.add(f'junction:{i}','junction',[q.coords[0]],station=spine.project(q))
    spans=[]
    for p in ports:
        if p.distance(exclusion)>.03 or p.distance(w.water)>35:continue
        probe=LineString([(p.x-190,p.y),(p.x+190,p.y)])
        if p.distance(w.canal)<35:
            vertical=LineString([(p.x,p.y-190),(p.x,p.y+190)])
            if vertical.intersection(exclusion).length<probe.intersection(exclusion).length:
                probe=vertical
        for g in get_parts(probe.intersection(exclusion)):
            if g.geom_type!='LineString' or g.distance(p)>.02 or g.length>185:continue
            if not g.crosses(w.water) or g.distance(w.reserve)<18:continue
            if g.distance(frame.boundary)<60 or g.distance(spine)<250:continue
            if any(g.distance(other)<400 for other in spans):continue
            if any(.03<g.distance(other)<60 for other in ports):continue
            spans.append(g)
    return connectors+spans


def districts(w,spine,routes,exclusion):
    faces=divisions(w.config.size_m,spine,routes,exclusion)
    fitted=[(face,*fit(face,w.config,i)) for i,face in enumerate(faces)]
    borders=union_all([p.boundary for p in faces],grid_size=.01)
    # Fixed intersections include the map edge, shore and highway crossings.
    frame=box(0,0,w.config.size_m,w.config.size_m)
    dividers=[spine.offset_curve(-38),spine.offset_curve(38),*routes,
              exclusion.boundary,frame.boundary]
    corners=union_all([g.intersection(h) for j,g in enumerate(dividers)
                       for h in dividers[:j]])
    roads,ports=connect_edges(fitted,borders,corners)
    connectors=links(w,spine,routes,ports,exclusion)
    mesh=[]
    for i,(face,_,patches) in enumerate(fitted):
        network=union_all([face.boundary,*roads[i]],grid_size=.01)
        for p in polygonize(network):
            if p.area<.01 or not face.contains(p.representative_point()):continue
            kind='voronoi' if patches.contains(p.representative_point()) else 'quad'
            mesh.append((p,kind))
        name=NAMES[i%len(NAMES)]
        if i>=len(NAMES):name+=f' {1+i//len(NAMES)}'
        w.add(f'hub:{i}','district',[face.representative_point().coords[0]],name=name,district=i)
    tree=STRtree(faces)
    def district(x,y):return int(tree.nearest(Point(x,y)))
    return union_all([g for group in roads for g in group]+connectors),district,mesh,borders


def node_borders(lines, borders):
    # Explicitly insert contact vertices before precision reduction. Otherwise
    # rounding a T junction on a diagonal can strand an endpoint a cm away.
    axis=union_all(borders)
    contacts=MultiPoint([p for g in lines for p in (g.coords[0],g.coords[-1])
                         if Point(p).distance(axis)<.025])
    return [snap(g,contacts,.025) for g in borders]


def space_minor_streets(lines,borders):
    """Keep the last 35 m of each approach clear of side junctions."""
    tree=STRtree(lines)
    accepted=set()
    for i,line in enumerate(lines):
        if line.distance(borders)<35:
            if any(.04<Point(p).distance(borders)<35 for p in (line.coords[0],line.coords[-1])):
                continue
            if any(j in accepted and line.intersection(lines[j]).distance(borders)<35
                   for j in tree.query(line,predicate='intersects')):
                continue
        accepted.add(i)
    return [line for i,line in enumerate(lines) if i in accepted]
