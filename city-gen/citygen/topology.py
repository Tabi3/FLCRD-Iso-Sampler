"""Regularized Voronoi fit. Rotate disjoint pairs of quad faces to introduce poles."""
from collections import defaultdict
from shapely import Polygon,box,MultiPoint,voronoi_polygons,union_all
import numpy as np

def cells(c):
    m=c.cells
    step=c.size_m/m
    rng=np.random.default_rng(c.seed+731)
    extent=box(0,0,c.size_m,c.size_m)
    sites=np.array([(i+.5,j+.5) for j in range(m) for i in range(m)])
    sites+=rng.uniform(-1,1,sites.shape)*c.distortion
    sites*=step
    def diagram(points,clip):
        shapes=voronoi_polygons(MultiPoint(points),extend_to=extent)
        return [p.intersection(clip) for p in shapes.geoms]
    if c.layout=='voronoi':
        return [(f,'voronoi') for f in diagram(sites,extent)]
    vertices={}
    for j in range(m+1):
        for i in range(m+1):
            p=np.array([i,j])*step
            if 0<i<m and 0<j<m:
                # Least squares intersection of four neighboring bisectors.
                near=sites[[(j-1)*m+i-1,(j-1)*m+i,j*m+i-1,j*m+i]]-p
                a=near-near.mean(axis=0)
                d=(near*near).sum(axis=1)
                fit=np.linalg.lstsq(2*a,d-d.mean(),rcond=None)[0]
                p+=np.clip(fit,-.28*step,.28*step)
            vertices[i,j]=p
    faces={(i,j):[(i,j),(i+1,j),(i+1,j+1),(i,j+1)] for i in range(m) for j in range(m)}
    patch=set()
    if c.layout=='hybrid':
        patch={(i,j) for i in (m//2,m//2+1) for j in (m//2,m//2+1)}
    used=set()
    opts=[(i,j,t) for i in range(1,m-2) for j in range(1,m-2) for t in (0,1)]
    rng.shuffle(opts)
    for i,j,t in opts:
        if len(used)>=6*c.poles:break
        a,b=(i,j),(i+1-t,j+t)
        ring=[(i+x,j+y) if not t else (i+y,j+x) for x,y in [(0,0),(1,0),(2,0),(2,1),(1,1),(0,1)]]
        if a in patch or b in patch or used.intersection(ring):continue
        if rng.random()<.5:ring=ring[2:]+ring[:2]
        used.update(ring)
        faces[a],faces[b]=ring[:4],ring[3:]+ring[:1]
    neighbors=defaultdict(set)
    for face in faces.values():
        for a,b in zip(face,face[1:]+face[:1]):
            neighbors[a].add(b)
            neighbors[b].add(a)
    for _ in range(5):
        vertices.update({k:.24*vertices[k]+.76*np.mean([vertices[v] for v in sorted(neighbors[k])],axis=0) for k in used})
    quad={k:Polygon([vertices[v] for v in face]) for k,face in faces.items()}
    result=[(p,'quad') for k,p in quad.items() if k not in patch]
    if patch:
        clip=union_all([quad[k] for k in sorted(patch)])
        pts=[quad[k].centroid.coords[0] for k in sorted(patch)]+[clip.centroid.coords[0]]
        result.extend((f,'voronoi') for f in diagram(pts,clip))
    if not all(p.is_valid and p.geom_type=='Polygon' for p,k in result) or abs(sum(p.area for p,k in result)-extent.area)>1:
        raise ValueError('Invalid district fit. Reduce distortion.')
    return result
