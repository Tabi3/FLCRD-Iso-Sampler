"""Draw report sheets directly from exported rasters and source geometry."""
from citygen.raster import *
from citygen import World
import sys
root=Path(sys.argv[1] if len(sys.argv)>1 else 'sample')
w=World.load(root/'sample.citydb')
info=json.loads((root/'map.json').read_text())
n=info['pixels']
s=info['size_m']
m=s/n
def get(k):return Image.open(root/(k+'.png')).convert('RGB')
def mask(k):return np.asarray(Image.open(root/(k+'_mask.png')))>0
deck=mask('deck')
z=dict(np.load(root/'layers.npz'))
ground=z['terrain']
slab=z['deck']
fig=Image.new('RGB',(1800,1680),'#112531')
ink=ImageDraw.Draw(fig)
def text(x,y,t,size=24,col='#e9edeb',b=False,anchor='lt'):
    ink.text((x,y),t,font=font(size,b),fill=col,anchor=anchor)
def legend(x,y,items):
    for col,title in items:
        ink.rounded_rectangle((x,y,x+20,y+20),4,fill='#'+col)
        text(x+31,y,title,20)
        x+=int(font(20).getlength(title))+65
text(66,48,'Elevated city districts',54,b=True)
text(1734,69,f'{s/1000:g} × {s/1000:g} km    /    {info["deck_percent"]:.1f}% deck coverage',26,'#99d9cd',anchor='rt')
sites=[f for f in w.select() if f['kind']=='deck' and f['step']==0]
if not sites:raise SystemExit('No decks available for the section')
site=w.entities['deck:1:0']
x,y=site['center']
angle=site['angle']
co,si=math.cos(angle),math.sin(angle)
def sample(u,v):
    return (int((x+co*u-si*v)/m),int(n-(y+si*u+co*v)/m))
v=np.linspace(-site['half_width']-35,site['half_width']+35,1669)
def cut(u):
    ix,iy=zip(*(sample(u,q) for q in v))
    return np.clip(iy,0,n-1),np.clip(ix,0,n-1)
def score(u):
    idx=cut(u)
    return (np.isfinite(z['support'][idx]).sum()+np.isfinite(z['building'][idx]).sum()
            +np.nan_to_num(z['upper_building'][idx]).sum()*.05)
u=max(np.arange(-site['half_length']*.85,site['half_length']*.85,2),key=score)
idx=cut(u)
overview=get('overview').resize((1000,1000),Image.Resampling.LANCZOS)
pen=ImageDraw.Draw(overview)
for f in w.select():
    if f['kind']=='district':
        a,b,_=f['points'][0]
        pen.text((a*1000/s,1000-b*1000/s),f['name'],font=font(20,True),anchor='mm',stroke_width=3,stroke_fill='#182e38',fill='white')
fig.paste(overview,(65,146))
q=round(3*max(site['half_length'],site['half_width'])/m)
xc,yc=sample(0,0)
crop=xc-q//2,yc-q//2,xc-q//2+q,yc-q//2+q
text(1115,151,'01    /    Below the station deck',29,b=True)
text(1115,203,'Supporting buildings and the rail passage',21,'#b1c5ca')
im=get('ground').crop(crop).resize((619,619),Image.Resampling.LANCZOS)
pen=ImageDraw.Draw(im)
def uv(p):
    return ((p[0]-crop[0])*619/q,(p[1]-crop[1])*619/q)
def pix(p):return uv((p[0]/m,n-p[1]/m))
for f in w.select():
    if f['kind']=='express':
        pen.line(list(map(pix,f['points'])),fill='#183948',width=14)
        pen.line(list(map(pix,f['points'])),fill='#65e8fc',width=7)
    if f['kind']=='deck' and f['surface']==1:
        pen.line(list(map(pix,f['points']+f['points'][:1])),fill='#fbdb83',width=4)
for i in range(0,len(v)-25,52):
    pen.line([uv(sample(u,v[i])),uv(sample(u,v[i+25]))],fill='#102636',width=4)
for pos,letter in [(v[0],'A'),(v[-1],'B')]:
    xx,r=uv(sample(u,pos))
    pen.ellipse((xx-17,r-17,xx+17,r+17),fill='#12202e')
    pen.text((xx,r),letter,fill='white',anchor='mm',font=font(18,True))
fig.paste(im,(1115,255))
legend(1115,904,[('935740','Bearing block'),('fbdb83','Deck edge'),('65e8fc','Track')])
text(1115,971,'Support footprint by site',27,b=True)
for i,d in enumerate(sorted(sites,key=lambda t:t['surface'])[:4]):
    text(1115,1021+i*37,f"Site {d['surface']}      {d['bearing_fraction']:.1%}      /      Lower deck at {d['elevation']:.1f} m datum",21,'#afd3d2')
text(65,1194,'02    /    Section A–B',30,b=True)
text(1735,1201,'Sampled across the station    /    Height in metres above datum',21,'#b1c5ca',anchor='rt')
ink.rectangle((65,1260,1734,1592),fill='#203c4b')
def py(h):return 1570-1.85*h
for h in (0,20,60,100,140):
    ink.line((65,py(h),1734,py(h)),fill='#34515f')
    text(75,py(h)-3,str(h)+' m',16,'#9fb8bd',anchor='lb')
for j,(iy,ix) in enumerate(zip(*idx)):
    a=65+j
    g=ground[iy,ix]
    ink.line((a,py(g),a,1592),fill='#486754')
    for k,col in [('building','#c5ab8d'),('support','#cb875c'),('deck','#4ec7bc'),('upper_building','#97ddc5'),('road','#ffdd8b'),('upper_street','#ffdd8b'),('express','#65e8fc')]:
        h=z[k][iy,ix]
        if not np.isfinite(h):continue
        low={'deck':h-2,'upper_building':slab[iy,ix],'support':g,'building':g}.get(k,h-1)
        if np.isfinite(low):ink.line((a,py(low),a,py(h+ (4 if k=='express' else 0))),fill=col)
legend(65,1620,[('cb875c','Bearing buildings'),('4ec7bc','Deck slab'),('ffdd8b','Roads'),('97ddc5','Above deck'),('c5ab8d','Below deck'),('65e8fc','Rail')])
fig.save(root/'atlas.png')
fig=Image.new('RGB',(1700,1890),'#112531')
ink=ImageDraw.Draw(fig)
text(60,52,'How the city fits together',48,b=True)
for j,(k,title,caption) in enumerate([('topology','District geometry','Gold  /  fitted quads      Mint  /  Voronoi      Coral  /  five arms'),('grading','Terrain adjustment','Blue  /  cut      Amber  /  fill      Dark  /  little change'),('ground','Ground plan','Dark  /  streets      Green  /  open space      Blue  /  water'),('transit','Transport and utilities','Peach + violet  /  metro    Cyan  /  express    Mint  /  sewers')]):
    x,y=60+(j%2)*815,147+864*(j//2)
    text(x,y,title,28,b=True)
    text(x,y+44,caption,20,'#afc7cd')
    fig.paste(get(k).resize((764,764),Image.Resampling.LANCZOS),(x,y+81))
fig.save(root/'systems.png')
