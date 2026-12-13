"""Separated development sites. Each uses a real district orientation and local road nodes."""
import math
import numpy as np
from shapely import LineString,Polygon,Point,union_all,prepare

def platforms(w,mesh,forbidden):
    c=w.config
    if c.max_city_levels<2 or c.deck_scale<=0:return
    s=c.size_m
    prepare(forbidden)
    nodes=sorted(w.graph().nodes)
    used=[]
    ramps=[]
    train=union_all([LineString(f['points']) for f in w.select() if f['kind']=='regional_train'])
    targets=[(.52,.54),(.39,.30),(.72,.69),(.69,.25),(.45,.78),(.78,.45)]
    for t,(tx,ty) in enumerate(targets[:c.sites]):
        i=t+1
        scale=c.deck_scale*s/3000*[1.18,.85,.97,.71,.87,.8][t]
        length=[220,182,216,169,190,170][t]*scale
        half=scale*[118,123,104,115,95,115][t]
        found=False
        for j,(cell,_) in sorted(enumerate(mesh),key=lambda pair:pair[1][0].centroid.distance(Point(tx*s,ty*s))):
            x,y=cell.centroid.coords[0]
            angle=math.radians(w.entities[f'cell:{j}']['angle']+90*(t%2))
            co,si=math.cos(angle),math.sin(angle)
            # Shear the flanks to follow the neighboring grid. Preserve horizontal
            # tangency at the two slip-road junctions.
            tilt=math.sin(math.radians(w.entities[f'cell:{j}']['angle']*3+.8))+(-.45 if i%2 else .45)
            def pt(u,v):
                U=u+[.35,-.47,.22][t%3]*v+.09*tilt*u*v/half
                V=v+[.31,-.26,.4][t%3]*max(0,abs(u)-.27*length)*(1 if u>0 else -.45)
                return x+co*U-si*V,y+si*U+co*V
            corners=[pt(a*length,b*half) for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]]
            shape=[(-1,-1),(-.27,-1),(.27,-1),(1,-1),(1,1),(.27,1),(-.27,1),(-1,1)]
            if i%3==2:shape[3:5]=[(.93,-1),(1.22,-.15),(.71,1)]
            if i%3==0:shape[-1:]=[(-.85,1),(-1.18,.1)]
            outline=Polygon([pt(a*length,b*half) for a,b in shape])
            ring=outline.buffer(-.34*half).buffer(.34*half,quad_segs=8)
            envelope=ring.buffer(110*scale)
            if any(envelope.distance(other)<55 for other in used):continue
            if envelope.intersects(w.sensitive) or envelope.distance(train)<60:continue
            if min(*envelope.bounds[:2],s-envelope.bounds[2],s-envelope.bounds[3])<10:continue
            summit=max(w.z(*p) for p in list(ring.exterior.coords)+[(x,y)]+corners)
            z=round(summit+c.deck_height+2*(t%3),1)
            align=[pt(0,-half),pt(-length,0),pt(0,half),pt(length,0)]
            align=[ring.exterior.interpolate(ring.exterior.project(Point(p))).coords[0] for p in align]
            # Connect two independent access slopes to actual network nodes.
            approaches=[]
            for sign in (-1,1):
                start=align[0 if sign<0 else 2]
                candidates=[]
                for node in nodes:
                    dx,dy=node[0]-start[0],node[1]-start[1]
                    along=(-dx*si+dy*co)*sign
                    across=abs((dx*co+dy*si)*sign)

                    if along<max(225,abs(z-node[2])*14+48) or along>680 or across>along*.5:continue
                    candidates.append((along+across,node))
                for _,node in sorted(candidates):
                    a=np.array(start)
                    b=np.array(node[:2])
                    n=np.array([-si,co])*sign
                    d=np.linalg.norm(b-a)
                    points=[]
                    for u in np.linspace(0,1,51):
                        k=u*u*(3-2*u)
                        xy=a+(b-a)*k+n*d*(u-k)
                        v=max(0.,(u*d-39*scale)/(d-39*scale))
                        points.append((*xy,z+(node[2]-z)*v*v*(3-2*v)))
                    path=LineString(points)
                    if any(path.distance(LineString(f["points"]))<8 for f in w.select() if f["kind"]=="support"):continue
                    if path.distance(w.sensitive)<9 or path.distance(train)<15 or any(path.distance(q)<15 for q in used+ramps):continue
                    approaches.append((points,path))
                    break
            if not approaches:continue
            if any(envelope.distance(q)<15 for q in ramps):continue
            found=True
            break
        if not found:continue
        coords=list(ring.exterior.coords)[:-1]
        # Insert access vertices into the rounded street loop.
        pairs=[(ring.exterior.project(Point(p)),p) for p in coords+align]
        ordered=[p for _,p in sorted(pairs)]
        def top(p):return (*p,z)
        def polygon(key,kind,g,**kwargs):
            w.add(key,kind,[top(p) for p in list(g.exterior.coords)[:-1]],surface=i,polygon=True,**kwargs)
        pads=[]
        for side in [-1,1]:
            for a in [-1,1]:
                l=length*(.60 if a==side else .44)
                h=(52+17*((a+side+t)%3))*scale
                base=(length*.19)*a
                pad=Polygon([pt(base+a*u,side*(half+v)) for u,v in [(0,15*scale),(l,15*scale),(l,h),(0,h)]])
                pads.append(pad)
        for sign in (-1,1):
            d=align[1 if sign<0 else 3]
            a=math.atan2(d[1]-y,d[0]-x)
            def expand(u,v):
                return (d[0]+scale*(u*math.cos(a)-v*math.sin(a)),d[1]+scale*(u*math.sin(a)+v*math.cos(a)))
            pads.append(Polygon([expand(u,v) for u,v in [(15,-40),(62,-36),(72,15),(25,37)]]))
        # Keep a clear throat where each ramp leaves the platform.
        rampclear=union_all([path.buffer(12) for _,path in approaches])
        trimmed=[]
        for pad in pads:
            p=pad.difference(rampclear)
            if p.geom_type=='MultiPolygon':p=max(p.geoms,key=lambda q:q.area)
            if p.area>230:trimmed.append(p)
        pads=trimmed
        bands=[ring.exterior.buffer(23*scale)]
        if i%3==1:
            bridge=LineString([align[0],align[2]])
            bands.append(bridge.buffer(14*scale))
            w.add(f'link_upper:{i}','upper_street',[top(align[0]),top(align[2])],'walk drive',9,surface=i)
        if i%3==0:
            plaza=Point(align[1]).buffer(.81*half)
            bands.append(plaza)
        deck=union_all(bands+[p.buffer(9*scale) for p in pads]).buffer(3).buffer(-3)
        if deck.geom_type!='Polygon':raise ValueError('Detached pad. Change deck scale.')
        used.append(deck)
        holes=[[top(p) for p in list(h.coords)[:-1]] for h in deck.interiors]
        polygon(f'deck:{i}','deck',deck,holes=holes,thickness=1.6,site=j,elevation=z)
        for k,pad in enumerate(pads):
            polygon(f'plot:d{i}-{k}','plot',pad,district=w.entities[f'cell:{j}']['district'])
        start=ordered.index(align[0])
        ordered=ordered[start:]+ordered[:start]+[ordered[start]]
        cuts=[k for k,p in enumerate(ordered) if p in align]
        for k,(a,b) in enumerate(zip(cuts,cuts[1:])):
            w.add(f'upper:{i}:{k}','upper_street',[top(p) for p in ordered[a:b+1]],'drive walk',13,surface=i)
        for k,(pts,path) in enumerate(approaches):
            ramps.append(path)
            w.add(f'ramp:{i}:{k}','deck_ramp',pts if k else pts[::-1],'drive',8,surface=i,oneway=len(approaches)>1)
        # Move standoffs sideways around streets, banks and rail reservations.
        anchors=[]
        samples=[ring.exterior.interpolate(d) for d in np.arange(0,ring.length,43)]
        samples.extend(p.centroid for p in pads)
        if i%3==1:samples.extend(bridge.interpolate(d) for d in np.arange(25,bridge.length,43))
        safe=deck.buffer(-3)
        for k,center in enumerate(samples):
            for r in [0,8,15,21,28,36]:
                choices=[Point(center.x+r*math.cos(u),center.y+r*math.sin(u)) for u in np.arange(0,6.28,.48)]
                q=next((q for q in choices if safe.contains(q) and not forbidden.intersects(q) and all(q.distance(path)>11 for path in ramps)
                        and all(q.distance(p)>18 for p in anchors)),None)
                if q is not None:break
            if q is not None:anchors.append(q)
        for k,q in enumerate(anchors):
            p=q.coords[0]
            foot=(*p,w.z(*p))
            w.add(f'pier:{i}:{k}','support',[foot,(*p,z-1.6)],width=4,surface=i)
        for k,tip in enumerate((align[1],align[3])):
            if not anchors:continue
            foot=min(anchors,key=lambda p:p.distance(Point(tip))).coords[0]
            ground=(*foot,w.z(*foot))
            entrance=min(nodes,key=lambda p:math.dist(p,ground))
            w.add(f'lift:{i}:{k}','lift',[entrance,ground,top(foot),top(tip)],'walk',2,surface=i)
