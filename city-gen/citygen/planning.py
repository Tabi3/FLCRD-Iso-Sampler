import math,random
import networkx as nx
from shapely import Polygon,LineString,box,union_all,Point,STRtree,segmentize
from shapely.ops import polygonize
from shapely.affinity import rotate
from .terrain import prepare,AREAS
from .hierarchy import highway, local_routes
from .divisions import districts, node_borders, space_minor_streets
from .networks import transit, viaducts
from .platforms import platforms, core_distance

def parts(g):
    if g.is_empty:return
    if g.geom_type in ('LineString','Polygon'):yield g
    else:
        for v in getattr(g,'geoms',[]):yield from parts(v)

def polygon(w,key,kind,g,**kwargs):
    w.add(key,kind,list(g.exterior.coords)[:-1],polygon=True,**kwargs)

def plan(w):
    c=w.config
    s=c.size_m
    if c.layout not in ('quad','voronoi','hybrid') or not 5<=c.cells<=20 or not 0<=c.distortion<=.4 or not 0<=c.grading<=1 or c.block<35 or s<1500:
        raise ValueError('Check layout, cells 5–20, distortion 0–.4, grading 0–1, block >=35 m, size >=1500 m')
    if not (0<=c.fringe_vacancy<=1 and 0<=c.core_x<=1 and 0<=c.core_y<=1
            and 0<=c.core_falloff<=25 and 0<c.min_bearing<=1 and c.max_reach>0
            and c.fringe_lot_scale>=1 and c.sites>=0 and c.terraces in (0,1)):
        raise ValueError("Invalid core, terrace, occupancy or support settings")
    prepare(w)
    rng=random.Random(c.seed)
    # Reserve public spaces before any road geometry exists.
    w.open_space=union_all([Point(x*s,y*s).buffer(s*.03) for x,y in
                            ((.35,.68),(.72,.34),(.58,.77),(.31,.24))]).difference(w.sensitive)
    w.reserve=w.reserve.union(w.open_space)
    w.sensitive=w.sensitive.union(w.open_space)
    for i,g in enumerate(parts(w.open_space)):
        polygon(w,f'open:{i}','park',g,reserved=True)
    for kind,shape in [('water',w.water),('protected',w.reserve),('forest',w.forest)]:
        for i,p in enumerate(parts(shape)):
            if p.area>100:
                if kind=='water':w.add(f'water:{i}',kind,[(x,y,c.water_level) for x,y in list(p.exterior.coords)[:-1]],polygon=True)
                else:polygon(w,f'{kind}:{i}',kind,p)
    # Keep the actual terrain mask and the planning setbacks separate.
    # Envelope each component independently so gaps between reserves stay usable.
    boxes=[box(*g.bounds) for g in parts(w.reserve)]
    for i,g in enumerate(boxes):
        polygon(w,f'protected_bounds:{i}','protected_bounds',g)
    w.reserve=union_all(boxes)
    w.sensitive=w.water.union(w.reserve)
    spine,profile=highway(w)
    frontage=[spine.offset_curve(k) for k in (-38,38)]
    routes=local_routes(w,spine)
    frame=box(0,0,s,s)
    # A shared clipping edge lets every incoming street node into the rim.
    exclusion=w.sensitive.buffer(24).buffer(-3).simplify(2)
    rim=exclusion.boundary.intersection(frame)
    majors,district,mesh,borders=districts(w,spine,routes,exclusion)
    corridor=spine.buffer(37.98)
    avoid=exclusion
    candidate={}
    for g in parts(majors):
        for p in (g.coords[0],g.coords[-1]):
            candidate.setdefault(p,[]).append(g.length)
    circles=[]
    axes=union_all([spine,*routes])
    for p,arms in sorted(candidate.items(),key=lambda pair:-min(pair[1])):
        if Point(p).distance(axes)>110 and len(arms)>=3 and min(arms)>110 and Point(p).distance(avoid)>80 and all(Point(p).distance(g)>850 for g in circles):
            circles.append(Point(p).buffer(rng.uniform(28,42),quad_segs=24))
            if len(circles)>=max(1,round(s/1400)):break
    rings=union_all(circles)
    majors=majors.difference(rings).union(rings.boundary) if circles else majors
    internal=list(parts(majors))
    dividers=[spine,*frontage,*routes,rim]
    majors=union_all([majors,*dividers])
    avoid=avoid.union(corridor)
    ports=[Point(p) for g in parts(majors) for p in (g.coords[0],g.coords[-1])
           if Point(p).distance(borders)<.04]
    def clear_access(line):
        if line.distance(borders)<25 and line.length<60:return False
        ends=[Point(p) for p in (line.coords[0],line.coords[-1]) if Point(p).distance(borders)<.04]
        if any(q.distance(p)<40 for q in ends for p in ports):return False
        ports.extend(ends)
        return True
    locals=[]
    alleys=[]
    for i,(cell,kind) in enumerate(mesh):
        x,y=cell.centroid.coords[0]
        d=district(*cell.representative_point().coords[0])
        edges=list(cell.exterior.coords)
        a,b=max(zip(edges,edges[1:]),key=lambda pair:math.dist(*pair))
        theta=(math.degrees(math.atan2(b[1]-a[1],b[0]-a[0]))+45)%90-45
        theta+=rng.uniform(-4,4)
        polygon(w,f'cell:{i}','cell',cell,holes=[list(h.coords) for h in cell.interiors],layout=kind,district=d,angle=theta)
        pitch=c.block*[.8,1.25,1.05,.88,1.43,.86,1.16][d%len(AREAS)]
        local=rotate(cell,-theta,origin=(x,y))
        a,b,A,B=local.bounds
        for axis in (0,1):
            lo,hi=(a,A) if axis else (b,B)
            count=max(1,round((hi-lo)/pitch))
            for j in range(1,count):
                if count>4 and rng.random()<.12:continue
                v=lo+(hi-lo)*(j+rng.uniform(-.12,.12))/count
                line=LineString([(v,b-1),(v,B+1)] if axis else [(a-1,v),(A+1,v)])
                clipped=rotate(line,theta,origin=(x,y)).intersection(cell).difference(avoid)
                for g in parts(clipped):
                    if g.length<pitch*.77 or g.intersects(rings.buffer(10)):continue
                    if g.interpolate(.5,normalized=True).distance(cell.boundary)<22:continue
                    p,q=g.coords[0],g.coords[-1]
                    if rng.random()<.115 and Point(q).distance(rim)>1:q=g.interpolate(.71,normalized=True).coords[0]
                    if clear_access(LineString([p,q])):locals.append(LineString([p,q]))
    locals=space_minor_streets(locals,borders)
    # Subdivide occasional full blocks with a narrow service street.
    for face in polygonize(union_all([majors,*locals],grid_size=.01)):
        if not 8500<face.area<34000 or rng.random()>c.alleys:continue
        x,y=face.centroid.coords[0]
        a=rotate(LineString([(x-250,y),(x+250,y)]),rng.uniform(-27,27),origin=(x,y))
        for g in parts(face.intersection(a)):
            if g.length>58 and g.distance(borders)>=35 and not g.intersects(avoid) and not g.intersects(rings.buffer(8)) and clear_access(g):alleys.append(g)
    fixed=node_borders(internal+locals+alleys,dividers)
    sources=[*internal,*fixed,*locals,*alleys]
    types=[19]*(len(sources)-len(locals)-len(alleys))+[rng.choice([7,9,10]) for g in locals]+[3.6]*len(alleys)
    tree=STRtree(sources)
    graph=nx.Graph()
    records=[]
    for j,line in enumerate(parts(union_all(sources,grid_size=.01))):
        if line.length<.001:continue
        a,b=line.coords[0],line.coords[-1]
        graph.add_edge(a,b)
        mid=line.interpolate(.5,normalized=True)
        width=types[tree.nearest(mid)]
        d=district(mid.x,mid.y)
        if width==19:width=[17,16,21,24,23,15,18][d%len(AREAS)]
        elif width>=7:width=round(width*[.9,1,1.15,1.1,1.3,.86,1][d%len(AREAS)],1)
        if mid.distance(spine)<.03:role='highway'
        elif any(mid.distance(g)<.03 for g in routes):role='local_highway'
        elif mid.distance(rim)<.03:role='boundary'
        elif min(mid.distance(g) for g in frontage)<.03:role='frontage'
        else:role='district_main' if width>=15 else 'minor'
        width={'local_highway':18,'boundary':12,'frontage':10,'highway':24}.get(role,width)
        records.append((a,b,line,width,role))
    main=nx.node_connected_component(graph,min(graph,key=lambda p:math.dist(p,spine.coords[0])))
    roads=[]
    piersafe=[]
    for i,(a,b,line,width,role) in enumerate(records):
        if a not in main or (line.length<.1 and min(graph.degree(a),graph.degree(b))==1):continue
        one=role=="minor" and width<=7 and rng.random()<.45

        if role in ('district_main','frontage') and line.length>80:
            from shapely.ops import substring
            count=math.ceil(line.length/70)
        else:count=1
        for part in range(count):
            section=substring(line,part/count,(part+1)/count,normalized=True) if count>1 else line
            pts3=[(x,y,profile(x,y) if Point(x,y).distance(spine)<.03 else
                   max(w.z(x,y),c.water_level+5-.085*Point(x,y).distance(w.water)))
                   for x,y in segmentize(section,16).coords]
            w.add(f'road:{i}:{part}','road',pts3,'walk drive',width,oneway=one,lanes=1 if width<8 else 2,surface=0,bridge=section.intersects(w.water),
                  connector=role=="district_main" and (line.intersects(w.water) or line.centroid.distance(spine)<38),
                  road_class=role,district=district(*line.centroid.coords[0]))
        roads.append(line)
        piersafe.append(line.buffer(width/2+4,quad_segs=3))
    transit(w,spine,None)
    forbidden=union_all([avoid,*piersafe]+[LineString([p[:2] for p in f['points']]).buffer(8) for f in w.select() if f['kind']=='regional_train'])
    platforms(w,mesh,forbidden,spine,routes)
    from .corridor import connect
    connect(w,spine,routes)
    reserved=[]
    for f in w.select():
        if f['kind']=='deck':
            reserved.append(Polygon(f['points']).buffer(3))
        elif f['kind'] in ('deck_ramp','express','regional_train','sky_link','service'):
            reserved.append(LineString(f['points']).buffer(9))
    viaducts(w,union_all([avoid,*piersafe]+[Polygon(f['points']) for f in w.select() if f['kind']=='deck']))
    obstructions=union_all(reserved)
    vacancies=random.Random(f'vacant/{c.seed}')
    count=0
    def split(p,d,depth=0):
        nonlocal count
        if p.geom_type!='Polygon' or p.area<150 or p.interiors:return
        distance=core_distance(c,*p.centroid.coords[0])
        scale=1+(c.fringe_lot_scale-1)*distance**1.6
        if p.area>AREAS[d%len(AREAS)]*scale*rng.uniform(1.3,1.66) and depth<9:
            a,b,A,B=p.bounds
            side=list(p.minimum_rotated_rectangle.exterior.coords)
            u,v=max(zip(side,side[1:]),key=lambda pair:math.dist(*pair))
            theta=math.degrees(math.atan2(v[1]-u[1],v[0]-u[0]))
            center=p.centroid
            local=rotate(p,-theta,origin=center)
            a,b,A,B=local.bounds
            m=a+(A-a)*rng.uniform(.425,.575)
            children=[rotate(local.intersection(q),theta,origin=center) for q in (box(a,b,m,B),box(m,b,A,B))]
            if all(child.geom_type=='Polygon' and child.area>140 for child in children):
                for q in children:split(q,d,depth+1)
                return
        if p.area>20000:return
        count+=1
        polygon(w,'plot:'+str(count),'plot',p,district=d,surface=0,core_distance=distance,
                occupied=vacancies.random()>=c.fringe_vacancy*distance**1.65)
    obstacles=union_all([w.sensitive.buffer(7),w.forest,obstructions,rings])
    venues=['stadium','arena']
    for i,face in enumerate(sorted(polygonize(roads),key=lambda g:-g.area)):
        if face.area<900 or face.area>125000:continue
        for p in parts(face.buffer(-11,join_style=2).difference(obstacles)):
            if p.area<260 or p.interiors:continue
            d=district(*p.centroid.coords[0])
            if (venues and p.area>(27000 if len(venues)>1 else 13500)) or rng.random()<.065:
                kind=venues.pop(0) if venues and p.area>(27000 if len(venues)>1 else 13500) else 'park'
                polygon(w,f'{kind}:{i}:{count}',kind,p)
            else:split(p,d)
