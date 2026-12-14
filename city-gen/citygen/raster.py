"""North-up sampling of the geometry. PNGs share a single signed vertical datum."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageColor
import numpy as np
from scipy import ndimage as nd
import math,json
from .terrain import prepare

def font(n,bold=False):
    try:return ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
    except OSError:return ImageFont.load_default(size=n)
def rgb(col):return ImageColor.getrgb('#'+col)
def render(w,folder,n=1536):
    if not hasattr(w,'terrain'):prepare(w)
    root=Path(folder)
    root.mkdir(exist_ok=True,parents=True)
    s=w.config.size_m
    m=s/n
    def resize(a):
        return np.asarray(Image.fromarray(a.astype('f')).resize((n,n),Image.Resampling.BILINEAR))
    z=resize(w.terrain).copy()
    base=resize(w.base)
    def pixel(p):return (round(p[0]/m-.5),round(n-.5-p[1]/m))
    def blank():return Image.new('I',(n,n))
    images={k:blank() for k in ['canal','natural_water','span','skyway','sky_link','service','frontage','highway','local_highway','boundary','local_skyway','bent','vacant','express','plot','cell','park','forest','stadium','arena','protected_bounds','protected','water','deck','lot','support','lift','station','road','major','alley','oneway','bridge','upper_street','deck_ramp','tram','regional_train','metro_a','metro_b','sewer','shaft','building','upper_building']}
    pens={k:ImageDraw.Draw(v) for k,v in images.items()}
    heights={k:np.zeros_like(z) for k in ['skyway','sky_link','service','express','deck','upper_street','deck_ramp','metro_a','metro_b','tram','regional_train','sewer','support','building','upper_building','road','lot']}
    # Exact longitudinal projection per segment inside the width of each curve.
    def segment(k,p,q,width):
        x,y,h=p
        dx,dy,dz=np.subtract(q,p)
        r=max(.72*m,width/2)
        i,j=pixel(p)
        a,b=pixel(q)
        pad=math.ceil(r/m)+1
        sl=np.s_[max(0,min(j,b)-pad):min(n,max(j,b)+pad+1),max(0,min(i,a)-pad):min(n,max(i,a)+pad+1)]
        yy,xx=np.ogrid[sl]
        u=(xx+.5)*m-x
        v=s-(yy+.5)*m-y
        t=np.clip((dx*u+dy*v)/max(1e-9,dx*dx+dy*dy),0,1)
        match=(u-t*dx)**2+(v-t*dy)**2<=r*r
        heights[k][sl][match]=(h+dz*t)[match]
    cells={}
    sites={}
    from shapely import get_parts
    for name,shape in [('canal',w.canal),('natural_water',w.natural_water)]:
        for poly in get_parts(shape):
            pens[name].polygon([pixel(p) for p in poly.exterior.coords],1)
            for hole in poly.interiors:pens[name].polygon([pixel(p) for p in hole.coords],0)
    for f in w.select():
        k=f['kind']
        pts=f['points']
        xy=[pixel(p) for p in pts]
        code=1
        if k=='plot':
            if f['surface']:k='lot'
            else:
                code=int(f['id'][5:])
                if not f.get('occupied', True):pens['vacant'].polygon(xy,1)
        if k=='building' and f['surface']:k='upper_building'
        if k=='cell':
            code=int(f['id'][5:])+1
            cells[code]=f['district']
        if k=='deck':
            code=f['surface']
            sites[code]=f
        if k=='metro':k='metro_a' if f['id'].startswith('metro:0:') else 'metro_b'
        if k in ('collector','access_tunnel'):k='sewer'
        if k not in pens:continue
        if f.get('polygon'):
            pens[k].polygon(xy,code)
            for hole in f.get('holes',[]):pens[k].polygon([pixel(p) for p in hole],0)
            if k in heights:
                # Restrict the height write to this polygon, including rotated steps.
                xs,ys=zip(*xy)
                sl=np.s_[max(0,min(ys)):max(ys)+1,max(0,min(xs)):max(xs)+1]
                if k in ('deck','support','lot','building','upper_building'):
                    y0,x0=sl[0].start,sl[1].start
                    local=Image.new('1',(sl[1].stop-x0,sl[0].stop-y0))
                    ImageDraw.Draw(local).polygon([(a-x0,b-y0) for a,b in xy],1)
                    heights[k][sl][np.asarray(local)]=pts[0][2]+f['height']
                else:
                    heights[k][sl]=pts[0][2]+f['height']
        elif k in ('bent','support','lift','station','shaft'):
            x,y=xy[1 if k=='lift' else 0]
            r=max(1,round(f['width']*.5/m))
            pens[k].ellipse((x-r,y-r,x+r,y+r),fill=1)
            if k=='support':heights[k][y-r:y+r+1,x-r:x+r+1]=pts[-1][2]
        else:
            width=max(1,round(f['width']/m))
            pens[k].line(xy,1,width,joint='curve')
            if k in heights:
                for p,q in zip(pts,pts[1:]):segment(k,p,q,f['width']+2*m)
            if k=='sky_link' and f.get('hosts'):pens['span'].line(xy,1,width)
            if k=='skyway' and f.get('host')=='local_highway':pens['local_skyway'].line(xy,1,width)
            if k=='road':
                if f.get('road_class') in ('frontage','highway','local_highway','boundary'):pens[f['road_class']].line(xy,1,width)
                if f['width']>=15:pens['major'].line(xy,1,width)
                if f['width']<5:pens['alley'].line(xy,1,width)
                if f['oneway']:pens['oneway'].line(xy,1,width)
    arrays={k:np.asarray(v) for k,v in images.items()}
    masks={k:v>0 for k,v in arrays.items()}
    z[masks['protected']]=base[masks['protected']]
    masks['bridge']=masks['road']&masks['water']
    for k in ('skyway','sky_link','service','express','road','deck_ramp','tram','metro_a','metro_b','sewer','regional_train','upper_street'):
        # Fill individual line join pixels beyond the sampled segment stroke.
        gap=(heights[k]==0)&masks[k]
        if gap.any() and np.any(heights[k]):
            nearest=nd.distance_transform_edt(heights[k]==0,return_distances=False,return_indices=True)
            heights[k][gap]=heights[k][nearest[0][gap],nearest[1][gap]]
    heights['road'][masks['bridge']]=np.maximum(heights['road'][masks['bridge']],w.config.water_level+5)
    heights['water']=np.full_like(z,w.config.water_level)
    values={'terrain':z,'base':base,'cut_fill':z-base}
    values.update({k:np.where(masks[k],v,np.nan) for k,v in heights.items()})
    for k,v in masks.items():
        Image.fromarray(v.astype('uint8')*255).save(root/(k+'_mask.png'))
    for k in ('cell','plot','deck'):
        Image.fromarray(arrays[k].astype('uint16')).save(root/(k+'_ids.png'))
    lo=math.floor(min(np.nanmin(a) for a in values.values() if np.isfinite(a).any()))-1
    hi=math.ceil(max(np.nanmax(a) for a in values.values() if np.isfinite(a).any()))+1
    for k,v in values.items():
        Image.fromarray(np.rint((np.nan_to_num(v,nan=lo)-lo)*65535/(hi-lo)).astype('uint16')).save(root/(k+'_height.png'))
    np.savez_compressed(root/'layers.npz',**values)
    meta=dict(seed=w.config.seed,size_m=s,pixels=n,m_per_pixel=m,z_min=lo,z_max=hi,deck_percent=round(100*masks['deck'].mean(),3),
        terrace_elevations_m={f['id']:f['elevation'] for f in w.select() if f['kind']=='deck'},areas_m2={k:round(float(a.sum())*m*m,1) for k,a in masks.items()})
    (root/'map.json').write_text(json.dumps(meta,indent=2))
    dy,dx=np.gradient(z,m)
    relief=np.clip(1+2*dx+2*dy,.6,1.3)
    area=np.zeros((n,n,3),dtype=float)
    for j,ch in enumerate([[109,183,200,108],[155,191,199,132],[153,158,166,106]]):
        area[:,:,j]=np.interp(z,[-12,0,11,33],ch)*relief
    def coat(a,k,c):a[masks[k]]=rgb(c)
    palette=np.array([rgb(c) for c in ('e2b580','c5b8d9','8dbcc7','dfca9f','99acb6','e1b4a4','c2cbd8')])
    tones=np.array([cells.get(i,0)%len(palette) for i in range(len(cells)+1)])
    marked=masks['plot']
    tint=np.random.default_rng(15).uniform(.9,1.07,arrays['plot'].max()+1)
    area[marked]=palette[tones[arrays['cell'][marked]]]*tint[arrays['plot'][marked],None]
    a=arrays['plot']
    area[marked&((a!=np.roll(a,1,0))|(a!=np.roll(a,1,1)))]=rgb('827b71')
    for k,c in [('forest','447f64'),('park','8db769'),('protected','285f55'),('water','27759b'),('road','455361'),('major','25394a'),('alley','747269'),('bridge','dedac5'),('stadium','b25849'),('arena','b25849')]:coat(area,k,c)
    area[masks['forest']|masks['protected']]*=relief[masks['forest']|masks['protected'],None]
    def image(a):return Image.fromarray(np.clip(a,0,255).astype('uint8'))
    coat(area,'vacant','c2c7a4')
    coat(area,'building','c08a60')
    coat(area,'support','935740')
    coat(area,'local_highway','863f23')
    coat(area,'highway','182938')
    coat(area,'frontage','76664a')
    coat(area,'service','ffae53')
    image(area).save(root/'ground.png')
    levels=root/'levels'
    levels.mkdir(exist_ok=True)
    def layer(name,items):
        canvas=np.zeros((n,n,4),dtype='uint8')
        for key,color in items:
            selected=masks[key] if isinstance(key,str) else key
            canvas[selected]=(*rgb(color),255)
        Image.fromarray(canvas).save(levels/(name+'.png'))
    image(area).save(levels/'ground.png')
    for key,color in [('metro_a','f49b57'),('metro_b','af85ec'),('sewer','32be96'),
                      ('tram','ffd45b'),('regional_train','fa567c'),('express','45c8fa'),
                      ('deck_ramp','ed7139'),('sky_link','ff9757'),('service','ffae53')]:
        layer(key,[(key,color)])
    for key,color in [('local_highway','eb9254'),('boundary','4faaa2'),('local_skyway','885bdb')]:
        layer(key,[(key,color)])
    for key,col in [('span','ffcf64'),('canal','3ad3ec'),('natural_water','367fad')]:
        layer(key,[(key,col)])
    layer('protected_bounds',[('protected_bounds','8cc5a2'),('protected','327d5d')])
    layer('highway',[('highway','183c5c'),('frontage','d29239')])
    layer('podiums',[('support','9a5944'),('service','ffae53')])
    layer('skyway',[('skyway','ba4a81'),('local_skyway','885bdb'),('sky_link','ed7139')])
    for f in w.select():
        if f['kind']!='deck':continue
        footprint=Image.new('1',(n,n))
        ImageDraw.Draw(footprint).polygon([pixel(p) for p in f['points']],1)
        cut=np.asarray(footprint)
        layer(f"site_{f['site']}_step_{f['step']}",[(cut,'137777')]+
              [(cut&masks[key],col) for key,col in [('lot','61c9b7'),('upper_building','b9edcd'),('upper_street','ffdd8b')]])
    layer('terraces',[('deck','137777'),('lot','61c9b7'),('upper_building','b9edcd'),('upper_street','ffdd8b')])
    layer('buildings',[('building','bb885d')])
    layer('upper_buildings',[('upper_building','72c9b4')])
    overlay=area.copy()
    overlay*=1-.38*nd.gaussian_filter(nd.shift(masks['deck'].astype('f'),(10,6)),4)[:,:,None]
    for k,c in [('deck','0b696d'),('lot','61c9b7'),('upper_building','b9edcd'),('upper_street','ffdd8b'),('deck_ramp','ed7139')]:coat(overlay,k,c)
    coat(overlay,'skyway','ba4a81')
    coat(overlay,'sky_link','ea7040')
    overall=image(overlay)
    pen=ImageDraw.Draw(overall)
    for f in w.select():
        if f['kind']=='lift':
            x,y=pixel(f['points'][1])
            pen.ellipse((x-6,y-6,x+6,y+6),fill='#ffffff',outline='#123646',width=2)
    overall.save(root/'overview.png')
    sub=area*.19+np.array([9,22,32])
    for k,c in [('sewer','7ee6c3'),('metro_a','feb776'),('metro_b','c590fc'),('regional_train','f1557d'),('tram','e8db5b'),('express','57dcff')]:
        sub[nd.maximum_filter(masks[k],size=3)]=rgb(c)
    coat(sub,'station','fffbea')
    image(sub).save(root/'transit.png')
    topo=area*.21+np.array([17,28,37])
    topo[masks['major']]=rgb('f4b36a')
    plan=image(topo)
    pen=ImageDraw.Draw(plan)
    adj={}
    for f in w.select():
        if f['kind']!='cell':continue
        pts=list(map(pixel,f['points']))
        if f['layout']=='voronoi':pen.polygon(pts,fill='#225659')
        pen.line(pts+[pts[0]],fill='#fcdb95' if f['layout']=='quad' else '#77f8de',width=4)
        for p,q in zip(pts,pts[1:]+pts[:1]):
            adj.setdefault(p,set()).add(q)
            adj.setdefault(q,set()).add(p)
    # Count noded shared boundaries, including T junctions along a neighboring edge.
    from shapely import union_all,LineString
    paths=[LineString([p[:2] for p in f['points']+[f['points'][0]]]) for f in w.select() if f['kind']=='cell']
    adj={}
    for line in union_all(paths,grid_size=.01).geoms:
        a,b=line.coords[0],line.coords[-1]
        for p in [a,b]:adj[p]=adj.get(p,0)+1
    for p,v in adj.items():
        x,y=pixel(p)
        if v in (3,5) and min(x,y,n-x,n-y)>6:
            pen.ellipse((x-7,y-7,x+7,y+7),fill='#86f3ca' if v==3 else '#ff745e',outline='#192535',width=2)
    plan.save(root/'topology.png')
    delta=z-base
    a=np.clip(abs(delta)/6,0,1)[:,:,None]
    result=np.where((delta>0)[:,:,None],rgb('f7aa61'),rgb('57b4ec'))
    image((1-a)*(relief[:,:,None]*np.array([33,49,58]))+a*result).save(root/'grading.png')
    return meta
