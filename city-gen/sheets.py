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
piers=mask('support')
z=np.load(root/'layers.npz')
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
text(66,48,'A city on stand-offs',54,b=True)
text(1734,69,f'{s/1000:g} × {s/1000:g} km    /    {info["deck_percent"]:.1f}% upper deck coverage',26,'#99d9cd',anchor='rt')
sites=[f for f in w.select() if f['kind']=='deck']
site=max(sites,key=lambda f:f['bounds'][2]-f['bounds'][0])
x,y,X,Y=site['bounds']
left,right=int((x-145)/m),int((X+145)/m)
top,bottom=int(n-Y/m),int(n-y/m)
# Select a narrow cut with the most intersected piers.
cols=[f['points'] for f in w.select() if f['kind']=='support' and f['surface']==site['surface']]
def depth(p):return int(n-p[0][1]/m)
band=10
def score(j):
    return sum(abs(depth(p)-j)*m<band for p in cols)*55+np.sum(deck[j,left:right])*.5+np.sum(mask_build[j,left:right])*.5
mask_build=mask('upper_building')
row=max(range(top,bottom),key=score)
overview=get('overview').resize((1000,1000),Image.Resampling.LANCZOS)
pen=ImageDraw.Draw(overview)
for f in w.select():
    if f['kind']=='district':
        a,b,_=f['points'][0]
        pen.text((a*1000/s,1000-b*1000/s),f['name'],font=font(20,True),anchor='mm',stroke_width=3,stroke_fill='#182e38',fill='white')
fig.paste(overview,(65,146))
q=int(max(right-left,bottom-top+60)*.87)
xc,yc=(left+right)//2,(top+bottom)//2
crop=xc-q//2,yc-q//2,xc-q//2+q,yc-q//2+q
text(1115,151,'01    /    Elevated district',29,b=True)
text(1115,203,'Plan view with supports projected onto the deck',21,'#b1c5ca')
im=get('overview').crop(crop).resize((619,619),Image.Resampling.LANCZOS)
pen=ImageDraw.Draw(im)
for p in cols:
    X0=(p[0][0]/m-crop[0])*619/q
    Y0=(depth(p)-crop[1])*619/q
    pen.ellipse((X0-4,Y0-4,X0+4,Y0+4),fill='white',outline='#182e38',width=1)
r=(row-crop[1])*619/q
for j in range(0,619,17):pen.line((j,r,j+10,r),fill='#12202e',width=3)
for xx,letter in [(21,'A'),(595,'B')]:
    pen.ellipse((xx-17,r-17,xx+17,r+17),fill='#12202e')
    pen.text((xx,r),letter,fill='white',anchor='mm',font=font(18,True))
fig.paste(im,(1115,255))
legend(1115,904,[('0b696d','Deck'),('ffdd8b','Street'),('ed7139','Ramp'),('ffffff','Pier / lift')])
text(1115,971,'Three separate elevated sites' if len(sites)==3 else f'{len(sites)} separate elevated sites',27,b=True)
for i,d in enumerate(sorted(sites,key=lambda t:t['surface'])[:4]):
    count=sum(f.get('surface')==d['surface'] and f['kind']=='support' for f in w.select())
    text(1115,1021+i*37,f"Site {d['surface']}     {d['elevation']:.1f} m datum     /     {count} supports",21,'#afd3d2')
text(65,1194,'02    /    Section A–B',30,b=True)
text(1735,1201,'Piers within 10 m of cut    /    Vertical scale exaggerated',21,'#b1c5ca',anchor='rt')
ink.rectangle((65,1260,1734,1592),fill='#203c4b')
left,right=crop[0],crop[2]
def px(j):return 65+1669*(j-left)/(right-left)
def py(h):return 1536-5.2*h
for h in (0,10,20,30,40):
    ink.line((65,py(h),1734,py(h)),fill='#34515f')
    text(75,py(h)-3,str(h)+' m',16,'#9fb8bd',anchor='lb')
pts=[(px(j),py(ground[row,j])) for j in range(left,right+1)]
ink.polygon(pts+[(1734,1592),(65,1592)],fill='#486754')
ink.line(pts,fill='#96c591',width=4)
for p in cols:
    if abs(depth(p)-row)*m<=band:
        a=px(p[0][0]/m)
        ink.line((a,py(p[1][2]),a,py(ground[row,int(p[0][0]/m)])+3),fill='#b4cace',width=9)
def runs(a):
    return np.flatnonzero(np.diff(np.r_[False,a[row,left:right],False])).reshape(-1,2)+left
for k,col in [('building','#c5ab8d'),('upper_building','#97ddc5')]:
    for a,b in runs(mask(k)):
        h=z[k][row,a]
        low=slab[row,a] if k=='upper_building' else ground[row,a]
        if np.isfinite(low) and h>low:ink.rectangle((px(a),py(h),px(b),py(low)),fill=col)
for a,b in runs(deck):
    h=slab[row,a]
    ink.rectangle((px(a),py(h),px(b),py(h)+9),fill='#4ec7bc')
for k in ('road','upper_street'):
    for a,b in runs(mask(k)):
        h=z[k][row,a]
        ink.line((px(a),py(h),px(b),py(h)),fill='#ffdd8b',width=5)
legend(65,1620,[('486754','Graded ground'),('b4cace','Supports'),('4ec7bc','Deck slab'),('ffdd8b','Roads'),('97ddc5','Upper buildings'),('c5ab8d','Ground buildings')])
fig.save(root/'atlas.png')
fig=Image.new('RGB',(1700,1890),'#112531')
ink=ImageDraw.Draw(fig)
text(60,52,'How the city fits together',48,b=True)
for j,(k,title,caption) in enumerate([('topology','District geometry','Gold  /  fitted quads      Mint  /  Voronoi      Coral  /  five arms'),('grading','Terrain adjustment','Blue  /  cut      Amber  /  fill      Dark  /  little change'),('ground','Ground plan','Dark  /  streets      Green  /  open space      Blue  /  water'),('transit','Transport and utilities','Peach + violet  /  metro    Pink  /  rail    Gold  /  tram    Mint  /  sewers')]):
    x,y=60+(j%2)*815,147+864*(j//2)
    text(x,y,title,28,b=True)
    text(x,y+44,caption,20,'#afc7cd')
    fig.paste(get(k).resize((764,764),Image.Resampling.LANCZOS),(x,y+81))
fig.save(root/'systems.png')
