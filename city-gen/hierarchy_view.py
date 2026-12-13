"""Visualize the reserved ground and road classes in generation order."""
from citygen import World
from citygen.raster import Image,ImageDraw,font
from pathlib import Path
import sys
root=Path(sys.argv[1] if len(sys.argv)>1 else 'sample')
w=World.load(root/'sample.citydb')
n=1200
r=n/w.config.size_m
out=Image.new('RGB',(1840,1380),'#102632')
d=ImageDraw.Draw(out)
d.text((46,32),'Road hierarchy    /    From land to local streets',font=font(42,True),fill='white')
canvas=Image.new('RGB',(n,n),'#304955')
pen=ImageDraw.Draw(canvas)
def draw(f,color,weight=0):
    p=[(x*r,n-y*r) for x,y,z in f['points']]
    if weight:pen.line(p,fill='#'+color,width=weight)
    else:pen.polygon(p,fill='#'+color)
for i,label in enumerate(['Reserved land','Intercity and local highways','Divisions and fitted streets','Interdistrict connections','Minor grids and alleys','Skyway and platform access']):
    if i==2:
        for f in w.select():
            if f['kind']=='cell':
                draw(f,['475d65','674d5c','335e5f','615e4e','454e70','305166','554867'][f['district']%7])
    for f in w.select():
        k=f['kind']
        role=f.get('road_class')
        if i in (0,2) and k=='protected_bounds':
            pen.rectangle([(f['bounds'][0]*r,n-f['bounds'][3]*r),
                           (f['bounds'][2]*r,n-f['bounds'][1]*r)],outline='#bbdf9b',width=4)
        if i in (0,2) and k in ('protected','water'):draw(f,'75ab7f' if k=='protected' else '498dc0')
        if i in (1,2) and role in ('highway','frontage'):draw(f,'ffcf71' if role=='highway' else 'ef8859',10 if role=='highway' else 4)
        if i in (1,2) and role=='local_highway':draw(f,'fa8058',9)
        if i==3 and 'station' in f and k=='junction':
            a,b,_=f['points'][0]
            pen.ellipse((a*r-10,n-b*r-10,a*r+10,n-b*r+10),fill='#f9b469')
        if i==2 and role=='boundary':draw(f,'69e0ce',6)
        if i==2 and role=='district_main' and not f.get('connector'):draw(f,'d0ece3',5)
        if i==3 and f.get('connector'):draw(f,'ffbc59',10)
        if i==4 and role=='minor':draw(f,'759598',2)
        if i==5 and k=='deck':draw(f,'2aaa94')
        if i==5 and k in ('service','skyway','sky_link','deck_ramp'):draw(f,'fcbb80' if k=='service' else 'be9aff' if f.get('host')=='local_highway' else 'f78eac',7)
    x,y=44+592*(i%3),115+620*(i//3)
    d.text((x,y),f'0{i+1}   {label}',font=font(25,True),fill='#cde8ea')
    out.paste(canvas.resize((560,560),Image.Resampling.LANCZOS),(x,y+44))
out.save(root/'hierarchy.png')
