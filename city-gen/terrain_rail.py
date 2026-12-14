"""Draw rail alignments over the actual graded terrain and export relief layers."""
from pathlib import Path
import sys,math
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from citygen import World
from citygen.raster import font

root=Path(sys.argv[1] if len(sys.argv)>1 else 'sample')
w=World.load(root/'sample.citydb')
a=np.load(root/'layers.npz')
n=len(a['terrain'])
m=w.config.size_m/n
colors=np.array([[32,72,86],[58,105,98],[105,143,112],[191,178,129],[216,209,182]])
def relief(z):
    z=gaussian_filter(z,1)
    y,x=np.gradient(z,m)
    shade=np.clip(1+2.8*(x+y),.52,1.38)
    rgb=np.stack([np.interp(z,[-18,0,12,25,40],col) for col in colors.T],axis=2)
    # North-up contours at five metre intervals.
    level=np.floor(z/5)
    shade[1:,:]*=np.where(np.diff(level,axis=0)!=0,.79,1)
    shade[:,1:]*=np.where(np.diff(level,axis=1)!=0,.79,1)
    return Image.fromarray(np.clip(rgb*shade[:,:,None],0,255).astype('uint8'))
for key in ('base','terrain'):
    land=relief(a[key])
    land.save(root/'levels'/f'{key}_relief.png')
land.paste('#215e83',mask=Image.open(root/'water_mask.png'))
mapview=Image.blend(land,Image.new('RGB',land.size,'#0c2735'),.39)
pen=ImageDraw.Draw(mapview)
def points(f):return [(x/m,n-y/m) for x,y,z in f['points']]
features=list(w.select())
for f in features:
    if f['kind']=='road':pen.line(points(f),'#96aaa4' if f['width']>=14 else '#607b78',max(1,round(f['width']/m*.55)))
for f in features:
    if f['kind']=='deck':
        p=points(f)
        pen.polygon(p,'#137477')
        pen.line(p+p[:1],'#8af4dc',max(2,n//420))
for f in features:
    if f['kind']=='upper_street':pen.line(points(f),'#98daca',max(2,n//300))
    if f['kind']=='cell' and f.get('platform'):
        p=points(f)
        pen.line(p+p[:1],'#b2eadb',max(1,n//800))
routes=[('metro:0:', 'Metro A','#ff9a77'),('metro:1:', 'Metro B','#c3a2ff'),
        ('regional:', 'Regional','#ffe39a'),('tram:', 'Tram','#a0ee74'),('express:', 'Express','#5addff')]
for prefix,title,color in routes:
    lines=[points(f) for f in features if f['id'].startswith(prefix)]
    for width,col in ((11,'#102536'),(6,color)):
        for p in lines:pen.line(p,col,max(1,round(width*n/1200)),joint='curve')
for f in sorted(features,key=lambda f:f.get('interchange',False)):
    if f['kind'] in ('station','tram_stop'):
        x,y=points(f)[0]
        r=n/(150 if f['kind']=='station' else 235)
        if f.get('interchange'):
            r*=1.7
            pen.ellipse((x-r,y-r,x+r,y+r),'#132433','white',max(2,int(r*.2)))
            r*=.51
        pen.ellipse((x-r,y-r,x+r,y+r),'white','#112838',max(1,int(r*.36)))
out=Image.new('RGB',(1760,1430),'#102636')
d=ImageDraw.Draw(out)
def label(x,y,text,size=25,col='#edf6ef',bold=False):
    d.text((x,y),text,fill=col,font=font(size,bold),anchor='lt')
label(48,45,'Railways and elevated districts',48,bold=True)
out.paste(mapview.resize((1210,1210),Image.Resampling.LANCZOS),(48,135))
label(1300,139,'Rail network',30,bold=True)
for j,(_,title,col) in enumerate(routes):
    y=210+j*52
    d.line((1300,y,1364,y),fill=col,width=7)
    label(1386,y-11,title)
label(1300,501,'Elevated cells',30,bold=True)
decks=sorted((f for f in features if f['kind']=='deck' and not f['step']),key=lambda f:f['site'])
for j,f in enumerate(decks):
    x,y=f['center']
    u,v=48+1210*x/w.config.size_m,1345-1210*y/w.config.size_m
    if any(f.get('interchange') and math.dist(f['points'][0][:2],(x,y))<w.config.size_m*.04 for f in features):u+=54
    d.ellipse((u-21,v-21,u+21,v+21),'#0c3040','#8af4dc',3)
    d.text((u,v),str(f['site']),font=font(23,True),fill='white',anchor='mm')
    ids=' + '.join(map(str,f.get('source_cells',[]))) or 'Terrace'
    if j<4:label(1300,569+j*50,f"{f['site']}    /    {ids}      {f['elevation']:.1f} m",23)
label(1300,785,'Deck heights above datum',20,'#afcbce')
label(1300,858,'Before grading',28,bold=True)
out.paste(relief(a['base']).resize((378,378),Image.Resampling.LANCZOS),(1300,916))
label(1300,1315,'5 m contours',22,'#afcbce')
label(48,1371,f'Seed {w.config.seed}     /     {w.config.size_m/1000:g} km across     /     Graded terrain     /     Dots mark stops    /    Double rings mark transfers',22,'#afcbce')
out.save(root/'rail_terrain.png')
