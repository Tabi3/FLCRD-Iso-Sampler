"""Terrain-fitted podiums. Coverage and reach are geometric screening rules only."""
import math
import random
import numpy as np
from shapely import Point, Polygon, LineString, union_all, maximum_inscribed_circle


def core_distance(c, x, y):
    return min(1., math.hypot(x/c.size_m-c.core_x, y/c.size_m-c.core_y)*2)


def components(shape):
    if shape.is_empty:
        return
    if shape.geom_type == 'Polygon':
        yield shape
    else:
        for g in getattr(shape, 'geoms', ()):
            yield from components(g)


def platforms(w, mesh, forbidden, spine, local_routes=()):
    c=w.config
    if c.max_city_levels<2 or not c.sites or not c.deck_scale:
        return
    if not .65<=c.deck_scale<=1.6 or not 16<=c.deck_height<=36:
        raise ValueError('Use deck scale .65–1.6 and nominal height 16–36 m')
    rng=random.Random(f'podiums/{c.seed}')
    from .hierarchy import access_nodes
    nodes=access_nodes(w)
    used=[]
    sites=[]
    # A weighted random permutation biases the search toward the core. Include
    # terrain variation in the score. Test road access before committing.
    candidates=[]
    for j,(cell,_) in enumerate(mesh):
        for p in [cell.centroid,cell.representative_point()]+[Point(.66*cell.centroid.x+.34*a,.66*cell.centroid.y+.34*b) for a,b in list(cell.exterior.coords)[:-1]]:
            x,y=p.coords[0]
            d=core_distance(c,x,y)
            variation=np.std([w.z(x+i,y+k) for i in (-120,0,120) for k in (-90,0,90)])
            weight=math.exp(-c.core_falloff*d)/(1+variation*.24)
            weight*=math.exp(-spine.distance(p)/170)
            candidates.append((rng.expovariate(weight),j,x,y))
    for _,j,x,y in sorted(candidates):
        if len(sites)>=c.sites:
            break
        if any(math.dist((x,y),q)<c.size_m*.155 for q in sites):
            continue
        theta=math.radians(w.entities[f'cell:{j}']['angle'])
        co,si=math.cos(theta),math.sin(theta)
        def xy(u,v):
            return (x+co*u-si*v,y+si*u+co*v)
        def rect(a,b,d,e):
            return Polygon([xy(a,b),xy(d,b),xy(d,e),xy(a,e)])
        scale=c.deck_scale
        L=scale*rng.uniform(133,181)
        W=scale*rng.uniform(89,112)
        deck=rect(-L,-W,L,W)
        if not Polygon([(0,0),(0,c.size_m),(c.size_m,c.size_m),(c.size_m,0)]).contains(deck.buffer(40)):
            continue
        if deck.distance(spine)<25 or deck.distance(spine)>c.size_m*.23:continue
        if any(deck.distance(route)<25 for route in local_routes):continue
        if deck.intersects(w.sensitive.buffer(15)) or deck.intersection(w.forest).area>.08*deck.area:
            continue
        if any(deck.distance(g)<40 for g in used):
            continue
        samples=[w.z(*xy(a,b)) for a in np.linspace(-L,L,15) for b in np.linspace(-W,W,11)]
        if np.ptp(samples)>9:
            continue
        z=round(float(np.median(samples))+c.deck_height,2)
        split=26*scale
        slope=np.mean([w.z(*xy(a,W))-w.z(*xy(a,-W)) for a in [-L,0,L]])
        rise=round(min(6.,3.5+abs(slope)*.5),2) if c.terraces and c.max_city_levels>=3 else 0
        steps=[(-W,split,z),(split,W,z+rise)] if rise else [(-W,W,z)]
        # Keep the center clear for a station gallery. Carve streets out of
        # chunky wings before accepting a deck, including a 4 m edge buffer.
        masses=[]
        for side,lo,hi in [(-1,-W+2,-10),(1,split+2 if rise else 10,W-2)]:
            for u,v in [(-L+5,-3),(3,L-5)]:
                land=rect(u,lo,v,hi).difference(forbidden)
                for g in components(land.buffer(-5,join_style=2).buffer(5,join_style=2).intersection(land)):
                    if g.area<240 or g.interiors:
                        continue
                    center,edge=maximum_inscribed_circle(g,tolerance=.25).coords
                    masses.append((math.dist(center,edge),side,g,center))
        if not masses:
            continue
        masses.sort(key=lambda f:-f[0])
        bearing=union_all([g for r,_,g,_ in masses])
        if bearing.area/deck.area<c.min_bearing or not bearing.buffer(c.max_reach).covers(deck):
            continue
        if any(max((r for r,k,_,_ in masses if k==side),default=0)<12 for side in [-1,1]):
            continue
        # Reserve a train alignment before subsequent sites or ground plots.
        station=not sites
        if station:
            ends=[]
            for direction in [-1,1]:
                lengths=[(c.size_m-q if a>0 else -q)/a for q,a in
                         [(x,direction*co),(y,direction*si)] if abs(a)>1e-8]
                ends.append(min(lengths)-2)
            if min(ends)<L+450 or LineString([xy(-ends[0],0),xy(ends[1],0)]).distance(w.reserve)<12:
                continue
        approaches=[]
        lane=-18*scale
        for sign in [-1,1]:
            start=xy(sign*L,lane)
            options=[]
            for node in nodes:
                dx,dy=node[0]-start[0],node[1]-start[1]
                along=(dx*co+dy*si)*sign
                across=-dx*si+dy*co
                if max(180,16*abs(z-node[2])+15)<along<730 and -along*.60<across<-9:
                    options.append((along+abs(across),node))
            for _,node in sorted(options):
                pts=[]
                for u in np.linspace(0,1,51):
                    t=u*u*(3-2*u)
                    a,b=np.array(start)+(np.array(node[:2])-start)*t+np.array([co,si])*sign*math.dist(start,node[:2])*(u-t)
                    v=max(0,(u-.04)/.96)
                    pts.append((a,b,z+(node[2]-z)*v*v*(3-2*v)))
                path=LineString(pts)
                if path.distance(w.sensitive)<10 or any(path.distance(g)<14 for g in used):
                    continue
                approaches.append((pts,path))
                break
        if len(approaches)<2:
            continue
        i=len(sites)+1
        sites.append((x,y))
        used.append(deck)
        def top(u,v,h=z):
            return (*xy(u,v),h)
        def emit(key,kind,shape,h,**attrs):
            w.add(key,kind,[(*p,h) for p in list(shape.exterior.coords)[:-1]],polygon=True,site=i,**attrs)
        for k,(a,b,h) in enumerate(steps):
            emit(f'deck:{i}:{k}','deck',rect(-L,a,L,b),h,surface=i,holes=[],thickness=2,
                 elevation=h,step=k,bearing_fraction=bearing.area/deck.area,
                 center=[x,y],angle=theta,half_length=L,half_width=W)
        if rise:
            emit(f'riser:{i}', 'riser', rect(-L,split-.4,L,split+.4),z-2,
                 surface=i,height=rise)
        for k,(pts,path) in enumerate(approaches):
            used.append(path)
            w.add(f'ramp:{i}:{k}','deck_ramp',pts if k else pts[::-1],'drive',8,surface=i,oneway=False)
        for side in [-1,1]:
            w.add(f'upper:{i}:{side}','upper_street',[top(side*L,lane),top(0,lane)],'drive walk',12,surface=i)
        if rise:
            # Long diagonal climb on the lower slab, ending at the upper edge.
            w.add(f'terrace:{i}','upper_street',[top(0,lane),top(78*scale,split,z+rise),
                top(78*scale,split+10,z+rise),top(-L+10,split+10,z+rise)],'drive walk',8,surface=i)
        # Short independent shops can occupy free land in the gallery alongside
        # the tracks. They carry no deck loads.
        if rise:
            shops=rect(-L+4,11,L-4,split-2).difference(forbidden)
            for k,g in enumerate(components(shops)):
                if g.area<180 or g.interiors:continue
                h=min(w.z(*q) for q in list(g.exterior.coords)[:-1])-.5
                emit(f'shop:{i}:{k}','building',g,h,height=min(10,z-h-5),surface=0,role='below',floors=2)
        # Only place tower pads on the solid part of a wing, after reserving
        # the actual road widths on both terraces.
        lanes=union_all([LineString([p[:2] for p in f['points']]).buffer(f['width']/2+3)
                         for f in w.select() if f['kind']=='upper_street' and f['surface']==i])
        pads={}
        best={}
        for k,(_,side,g,_) in enumerate(masses):
            for pad in components(g.buffer(-1).difference(lanes)):
                if pad.area<180 or pad.interiors:continue
                center,edge=maximum_inscribed_circle(pad,tolerance=.15).coords
                r=math.dist(center,edge)
                if r>=7 and r>pads.get(k,(0,))[0]:
                    pads[k]=(r,pad,center)
                    if r>best.get(side,(0,))[0]:best[side]=(r,k)
        towers={k for radius,k in best.values() if radius>=10}
        selected=set(sorted(pads,key=lambda k:(k in towers,pads[k][0]),reverse=True)[:7])
        for k,(radius,side,g,center) in enumerate(masses):
            h=z+(rise if side==1 else 0)
            floor=min(w.z(*q) for q in list(g.exterior.coords)[:-1])-1
            key=f'podium:{i}:{k}'
            tower=k in towers
            emit(key,'support',g,floor,height=h-2-floor,surface=i,role='through' if tower else 'bearing',
                 floors=int((h-2-floor)/3.5),roof=h-2)
            if k not in selected:
                continue
            radius,pad,center=pads[k]
            plot=f'plot:d{i}-{k}'
            emit(plot,'plot',pad,h,
                 surface=i,district=w.entities[f'cell:{j}']['district'],foundation=key,
                 role='through' if tower else 'above',pad_center=center,radius=radius,tower_floors=rng.randint(23,38) if tower else rng.randint(3,8))
            if tower:
                ground=(*center,w.z(*center))
                street=min(nodes,key=lambda q:math.dist(q,ground))
                landing=top(-L+10,split+10,h) if side==1 and rise else top(0,lane)
                w.add(f'lift:{i}:{k}','lift',[street,ground,(*center,h)],'walk',2,surface=i,foundation=key)
                w.add(f'landing:{i}:{k}','corridor',[(*center,h),landing],'walk',2,surface=i,foundation=key)
        if station:
            from .networks import cross_city_train
            line=cross_city_train(w,xy,ends,L,z,i)
            used.append(line)
