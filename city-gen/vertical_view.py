"""Elevation and waterway report for cell-scale platforms."""
import sys
from pathlib import Path
from PIL import Image,ImageDraw
from citygen import World
from citygen.raster import font

root=Path(sys.argv[1] if len(sys.argv)>1 else 'city7')
w=World.load(root/'sample.citydb')
features=list(w.select())
decks=sorted([f for f in features if f['kind']=='deck'],key=lambda f:f['site'])
out=Image.new('RGB',(1800,1440),'#10242f')
d=ImageDraw.Draw(out)
def label(x,y,t,size=24,color='#ebf4f1',bold=False):
    d.text((x,y),t,font=font(size,bold),fill=color,anchor='lt')
label(48,42,'Elevated districts and waterways',50,bold=True)
label(1640,63,f'Seed {w.config.seed}',24,'#b8d1cd')
n=1240
scale=n/w.config.size_m
tile=Image.new('RGB',(n,n),'#233d47')
pen=ImageDraw.Draw(tile)
def points(f):return [(x*scale,n-y*scale) for x,y,z in f['points']]
for k,col in [('forest','#29494a'),('park','#3b625d'),('protected','#457464')]:
    for f in features:
        if f['kind']==k:pen.polygon(points(f),col)
for k,col in [('natural_water','#387cb1'),('canal','#37d8ea')]:
    tile.paste(col,mask=Image.open(root/(k+'_mask.png')).resize(tile.size))
palette=['#319587','#43b897','#95c580','#efad61','#ed7754']
def tone(h):return palette[min(4,max(0,int((h-16)/4)))]
for k in ('road','deck','upper_street','skyway','deck_ramp','sky_link'):
    for f in features:
        if f['kind']!=k:continue
        p=points(f)
        if k=='deck':
            pen.polygon(p,tone(f['ground_offset']))
            pen.line(p+p[:1],'#faeed1',3)
        elif k=='road':
            pen.line(p,'#9aafb0' if f['width']>=14 else '#58737a',max(1,int(scale*f['width']*.72)))
        elif k=='upper_street':pen.line(p,'#fff4cf',4)
        else:
            col={'skyway':'#c392df','deck_ramp':'#eb8e89','sky_link':'#ffd36b'}[k]
            width=7 if k=='sky_link' else 4
            pen.line(p,'#10242f',width+3)
            pen.line(p,col,width)
for f in decks:
    x,y=f['center']
    u,v=x*scale,n-y*scale
    pen.ellipse((u-21,v-21,u+21,v+21),'#10242f','white',2)
    pen.text((u,v),str(f['site']),font=font(23,True),fill='white',anchor='mm')
out.paste(tile,(48,140))
label(1330,146,'Roof heights',33,bold=True)
label(1330,202,'Above median site ground',23,'#b8d1cd')
for j,f in enumerate(decks[:7]):
    y=266+68*j
    h=f['ground_offset']
    label(1330,y,str(f['site']),25,bold=True)
    d.rectangle((1375,y,1375+h*6,y+22),fill=tone(h))
    label(1640,y,f'{h:.1f} m')
for j,(col,name) in enumerate([('#ffd36b','Elevated links'),('#c392df','Main and local skyways'),('#eb8e89','Ground ramps'),('#387cb1','Natural water'),('#37d8ea','Excavated canal')]):
    y=765+54*j
    d.line((1330,y,1380,y),fill=col,width=8)
    label(1400,y-10,name)
label(1330,1060,'Water before streets',27,bold=True)
for j,(k,name) in enumerate([('natural_water','Natural'),('water','With canal')]):
    x=1330+j*218
    tile=Image.new('RGB',(200,200),'#2c4550')
    tile.paste('#78d6ea',mask=Image.open(root/(k+'_mask.png')).resize(tile.size))
    out.paste(tile,(x,1116))
    label(x,1336,name,21,'#b8d1cd')
out.save(root/'vertical.png')
