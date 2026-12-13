import math,random
from shapely import Polygon,maximum_inscribed_circle

def build(w,f,inside):
    if not f.get('occupied',True):return
    idx=f['id'][5:]
    key='building:'+idx
    poly=Polygon([p[:2] for p in f['points']])
    if not poly.is_valid:return
    center,e=maximum_inscribed_circle(poly,tolerance=.2).coords
    x,y=center
    h=min(22,.65*math.dist(center,e))
    if 'pad_center' in f:
        x,y=f['pad_center']
        h=min(22,.65*f['radius'])
    if h<3.3:return
    level=f['surface']
    z=f['points'][0][2] if level else w.z(x,y)
    if not hasattr(w,'anchors'):
        w.anchors={}
        for road in w.select():
            if road['kind'] in ('road','upper_street'):
                w.anchors.setdefault(road['surface'],set()).update(map(tuple,[road['points'][0],road['points'][-1]]))
    anchor=min(w.anchors[level],key=lambda p:math.dist(p[:2],center))
    sign=1 if anchor[1]>y else -1
    def p(a,b,j=0):return (x+a,y+b*sign,z+3.5*j)
    def rect(a,b,c,d,j=0):return [p(a,b,j),p(c,b,j),p(c,d,j),p(a,d,j)]
    floors=random.Random(f'{w.config.seed}/{idx}').randint(1,w.config.floors)
    floors=f.get('tower_floors',floors)
    if key not in w.entities:
        w.add(key,'building',rect(-h,-h,h,h),polygon=True,height=3.5*floors,surface=level,entrance=p(0,h),floors=floors,
              foundation=f.get('foundation',''),role=f.get('role','ground'))
        w.add(key+'/entry','entrance',[anchor,p(0,h)],'walk',1.5)
    if f.get('role')=='through':
        # The podium lift continues into the upper building's ground lobby.
        w.add(key+'/lobby','corridor',[p(0,0),p(0,h)],'walk',1.8,foundation=f['foundation'])
    if inside:
        w.entities[key]['detailed']=True
        for j in range(floors):
            k=f'{key}/{j}'
            w.add(k+'/floor','floor',rect(-h,-h,h,h,j),polygon=True,inside=True)
            w.add(k+'/core','elevator' if j else 'corridor',[p(0,0,j-1) if j else p(0,h),p(0,0,j)],'walk',1.4,inside=True)
            for a in (-1,1):
                for b in (-1,1):
                    name=f'{k}/{a}/{b}'
                    center=p(a*(h+1)/2,b*h/2,j)
                    w.add(name,'room',rect(a,0,a*h,b*h,j),polygon=True,center=center,building=key,inside=True)
                    w.add(name+'/door','door',[p(0,0,j),p(0,b*h/2,j),p(a,b*h/2,j),center],'walk',1,inside=True)
    return w.entities[key]
