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
for i,label in enumerate(['Reserved land','Highway and frontage','District branches','Primary cells','Minor grids and alleys','Skyway and platform access']):
    for f in w.select():
        k=f['kind']
        role=f.get('road_class')
        if i==0 and k in ('protected','water'):draw(f,'75ab7f' if k=='protected' else '498dc0')
        if i==1 and role in ('highway','frontage'):draw(f,'ffcf71' if role=='highway' else 'ef8859',10 if role=='highway' else 4)
        if i==2 and k=='district':
            a,b,_=f['points'][0]
            pen.ellipse((a*r-10,n-b*r-10,a*r+10,n-b*r+10),fill='#f9b469')
        if i==2 and f.get('branch'):draw(f,'ffca76',8)
        if i==3 and role=='district_main' and not f.get('branch'):draw(f,'d0ece3',5)
        if i==4 and role=='minor':draw(f,'759598',2)
        if i==5 and k=='deck':draw(f,'2aaa94')
        if i==5 and k in ('service','skyway','sky_link','deck_ramp'):draw(f,'fcbb80' if k=='service' else 'f78eac',7)
    x,y=44+592*(i%3),115+620*(i//3)
    d.text((x,y),f'0{i+1}   {label}',font=font(25,True),fill='#cde8ea')
    out.paste(canvas.resize((560,560),Image.Resampling.LANCZOS),(x,y+44))
out.save(root/'hierarchy.png')
