"""Project actual GIS footprints onto a local axonometric view and rail profile."""
import sys
from pathlib import Path
import math
from PIL import Image,ImageDraw
from citygen import World
from citygen.raster import font

root=Path(sys.argv[1] if len(sys.argv)>1 else 'sample')
w=World.load(root/'sample.citydb')
site=w.entities.get('deck:1:0')
if site is None:raise SystemExit('No podium site available for the oblique view')
cx,cy=site['center']
angle=site['angle']
co,si=math.cos(angle),math.sin(angle)
s=2
W,H=1800,1420
im=Image.new('RGB',(s*W,s*H),'#112733')
draw=ImageDraw.Draw(im)
def txt(x,y,title,size=22,color='#dce9e9',bold=False,align='lt'):
    draw.text((x*s,y*s),title,font=font(size*s,bold),fill=color,anchor=align)
def line(pts,color,width=1):
    draw.line([(x*s,y*s) for x,y in pts],fill=color,width=round(s*width),joint='curve')
def poly(pts,color):
    draw.polygon([(x*s,y*s) for x,y in pts],fill=color)
def local(p):
    x,y,z=p
    return ((x-cx)*co+(y-cy)*si,(y-cy)*co-(x-cx)*si,z)
def xy(u,v):
    return cx+co*u-si*v,cy+si*u+co*v
scale=3.65*min(1,165/site['half_length'],155/site['half_width'])
def project(p):
    u,v,z=local(p)
    return (900+scale*(.8*u+.6*v),659+scale*(.31*u-.413*v-.9*(z-site['elevation']+12)))
def block(f,roof,light,dark,depth=0):
    foot=[project((x,y,z-depth)) for x,y,z in f['points']]
    rise=(depth or f['height'])*.9*scale
    top=[(x,y-rise) for x,y in foot]
    for i in sorted(range(len(top)),key=lambda i:foot[i][1]+foot[i-1][1]):
        a,b=foot[i-1],foot[i]
        col=light if (b[0]-a[0])*(b[1]-a[1])>0 else dark
        poly([a,b,top[i],top[i-1]],col)
        if f['kind'] in ('building','support'):
            for k in range(1,int(rise/(scale*.9*3.5))):
                h=k*scale*.9*3.5
                line([(a[0],a[1]-h),(b[0],b[1]-h)],'#25445a',.8)
    poly(top,roof)
    line(top+[top[0]],light,1)
def depth(f):
    return sum(project(p)[1] for p in f['points'])/len(f['points'])
def draw_paths(k,col,width=1):
    for f in features:
        if f['kind']==k:
            line(list(map(project,f['points'])),col,max(1,width*f['width']*scale))
features=[f for f in w.select((cx-440,cy-440,cx+440,cy+440)) if f.get('surface',0) in (0,1)]
for u in range(-500,500,10):
    for v in range(-500,500,10):
        def ground(a,b):
            x,y=xy(a,b)
            return project((x,y,w.z(x,y)))
        h=w.z(*xy(u,v))
        poly([ground(u,v),ground(u+10,v),ground(u+10,v+10),ground(u,v+10)],(53,81+int(h*.5),83))
for f in features:
    if f['kind']=='plot' and not f['surface']:
        poly([project(p) for p in f['points']],'#53716e' if f['occupied'] else '#405f5f')
draw_paths('road','#233b47',.72)
for f in features:
    if f['kind']=='bent':
        line(list(map(project,f['points'])),'#96b3b0',3.5*scale)
draw_paths('express','#103043',1.5)
draw_paths('express','#65e8fc',.88)
for f in sorted(features,key=depth):
    if f['kind']=='support':
        block(f,'#da9269','#c98960','#8f5442')
    elif f['kind']=='building' and f.get('role')=='below':
        block(f,'#efd392','#e7b675','#a17c59')
draw_paths('deck_ramp','#ef9256',.8)
for f in sorted(features,key=depth):
    if f['kind']=='riser':block(f,'#1b565a','#1b565a','#1b565a')
    if f['kind']=='deck':block(f,'#368f89','#8ed5bf','#174c55',f['thickness'])
draw_paths('upper_street','#ffda88',.79)
for f in sorted(features,key=depth):
    if f['kind']=='building' and f['surface']:
        block(f,'#d2f7e7','#8ccabc','#469596')
def box(a,b,c,d,color):
    draw.rectangle((a*s,b*s,c*s,d*s),fill=color)
box(0,0,W,113,'#112733')
txt(50,27,'The station district',43,bold=True)
txt(52,82,'01    /    Elevated district above an active street and rail corridor',19,'#adc7cc')
txt(1740,38,'Building-supported decks',26,'#97e2cb',True,'rt')
txt(1740,77,'Site 01     /     Orthographic study',19,'#adc7cc',False,'rt')
box(0,981,W,H,'#112733')
for x,col,name in [(52,'#c98960','Bearing buildings'),(380,'#8ccabc','Upper floors'),(665,'#ffda88','Upper streets'),(962,'#ef9256','Ramps'),(1180,'#65e8fc','Express rail'),(1470,'#53716e','Ground plots')]:
    box(x,1012,x+22,1034,col)
    txt(x+34,1013,name,21)
txt(52,1088,'02    /    Express line profile',28,bold=True)
txt(1740,1090,'Vertical scale exaggerated',20,'#adc7cc',False,'rt')
tracks=sorted([f for f in w.select() if f['kind']=='express'],key=lambda f:f['id'])
if tracks:
    points=[p for f in tracks for p in f['points']]
    total=math.dist(points[0][:2],points[-1][:2])
    def px(p):return 55+1685*math.dist(points[0][:2],p[:2])/total
    def py(h):return 1300-h*3.6
    floor=[(px(p),py(w.z(*p[:2]))) for p in points]
    poly(floor+[(1740,1360),(55,1360)],'#42615d')
    line(floor,'#83b59a',3)
    for f in tracks:
        pts=f['points']
        if f['structure']=='gallery':
            x=px(pts[0])
            y=py(site['elevation'])
            box(x,y,px(pts[-1]),y+8,'#fcce85')
        line([(px(p),py(p[2])) for p in pts],'#65e8fc',5)
    for j,title in [(0,'Tunnel'),(1,'At grade'),(4,'Inside podium'),(6,'Viaduct')]:
        x=px(tracks[j]['points'][len(tracks[j]['points'])//2])
        txt(x,1136,title,21,align='mt')
    txt(55,1381,'Elevation sampled along the route    /    Cyan shows the track and green shows the land surface.',18,'#adc7cc')
im.resize((W,H),Image.Resampling.LANCZOS).save(root/'oblique.png')
