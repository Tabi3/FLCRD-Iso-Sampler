"""Parallel projection from the same sampled surfaces as the plan."""
from citygen.raster import *
from citygen import World
import sys
root=Path(sys.argv[1] if len(sys.argv)>1 else 'sample')
w=World.load(root/'sample.citydb')
a=np.load(root/'layers.npz')
n=len(a['terrain'])
step=w.config.size_m/n
site=w.entities['deck:1']
l,b,r,t=site['bounds']
x,y=(l+r)/2,(b+t)/2
extent=max(r-l,t-b)*1.75
# North is up. Oversample each scan line in screen space.
W,H=3200,1940
S=W/extent
factor=3.6
angle=.28
co,si=math.cos(angle),math.sin(angle)
def project(p):
    u,v,z=p
    return (W/2+S*((u-x)*co+(v-y)*si),H*.56-S*((v-y)*co-(u-x)*si)*.48-S*factor*(z-12))
def mask(k):return np.asarray(Image.open(root/(k+'_mask.png')))>0
shadow=nd.gaussian_filter(nd.shift(mask('deck').astype('f'),(14,12)),3)
floor=np.asarray(Image.open(root/'ground.png')).astype('f')
floor=(floor*.8+np.array([26,30,33]))*(1-.42*shadow[:,:,None])
mats=[('terrain',floor.astype('uint8')),('deck','168781'),('lot','68bda9'),('deck_ramp','ef773e'),('upper_street','ffe39c')]
im=Image.new('RGB',(W,H),'#182f3d')
d=ImageDraw.Draw(im)
def block(pts,h,top,side,front):
    base=list(map(project,pts))
    roof=[project((x,y,z+h)) for x,y,z in pts]
    for i in sorted(range(len(pts)),key=lambda i:base[i][1]+base[i-1][1]):
        d.polygon([base[i],base[i-1],roof[i-1],roof[i]],fill=side if abs(base[i][0]-base[i-1][0])<abs(base[i][1]-base[i-1][1]) else front)
    d.polygon(roof,fill=top)
def blocks(level):
    buildings=[f for f in w.select((x-extent,y-extent,x+extent,y+extent)) if f['kind']=='building' and bool(f['surface'])==level]
    for f in sorted(buildings,key=lambda f:project(f['points'][0])[1]):
        block(f['points'],f['height'],*(['#abebd8','#156a6b','#388e85'] if level else ['#e3ceab','#786459','#b99273']))
for k,color in mats:
    field=a[k]
    if k=='deck':
        blocks(False)
        for f in w.select():
            if f['kind']=='support':
                u,v=map(project,f['points'])
                d.line([u,v],fill='#244655',width=15)
                d.line([(p[0]-3,p[1]) for p in [u,v]],fill='#a6d4cf',width=7)
    j,i=np.ogrid[:H,:W]
    q=(i-W/2)/S
    p=(H*.56-j)/(.48*S)
    h=np.full((H,W),site['elevation'] if k!='terrain' else 12,dtype='f')
    if k=='deck_ramp':
        # Ramps are interpolated from their individual 3D centerlines.
        for f in w.select():
            if f['kind']=='deck_ramp':
                pts=list(map(project,f['points']))
                d.line(pts,fill='#62382b',width=30,joint='curve')
                d.line(pts,fill='#f69154',width=23,joint='curve')
        continue
    for repeat in range(3 if k=='terrain' else 1):
        v=p-factor*(h-12)/.48
        u1=(x+q*co-v*si)/step-.5
        v1=n-.5-(y+q*si+v*co)/step
        if k=='terrain':h=nd.map_coordinates(field,[v1,u1],order=1,mode='nearest')
    col=np.clip(np.rint(u1).astype(int),0,n-1)
    row=np.clip(np.rint(v1).astype(int),0,n-1)
    if k=='terrain':
        im=Image.fromarray(color[row,col])
        d=ImageDraw.Draw(im)
    else:
        m=Image.fromarray(np.isfinite(field[row,col]).astype('uint8')*255)
        if k=='deck':im.paste('#095059',(0,20,W,H+20),m)
        im.paste('#'+color,(0,0,W,H),m)
        d=ImageDraw.Draw(im)
blocks(True)
im=im.resize((1600,970),Image.Resampling.LANCZOS)
d=ImageDraw.Draw(im)
d.rectangle((0,0,1600,90),fill='#122732')
d.text((38,23),'Stand-off district   /   Civic',font=font(35,True),fill='white')
d.text((1560,35),'Vertical scale ×3.6     •     Selected buildings',anchor='rt',font=font(23),fill='#a5dace')
im.save(root/'oblique.png')
