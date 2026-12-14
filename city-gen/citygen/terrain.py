import math
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from shapely import Polygon,union_all,LineString,box
import contourpy

HUBS=[(.36,.78),(.66,.82),(.25,.46),(.52,.51),(.81,.43),(.34,.2),(.66,.18)]
NAMES=['Market','Campus','Harbour','Civic','Depot','Gardens','Hospital']
AREAS=[450,3000,1900,950,4200,625,2200]
def outlines(a,s):
    axis=np.linspace(0,s,len(a))
    rings,offsets=contourpy.contour_generator(x=axis,y=axis,z=a[::-1].astype(float),fill_type='OuterOffset').filled(.5,2.)
    return union_all([Polygon(v[:k[1]],[v[i:j] for i,j in zip(k[1:],k[2:])]).buffer(0)
                      for v,k in zip(rings,offsets)]).simplify(3)

def reserve_mask(candidate):
    """Keep edge terrain and major interior barriers, before user overrides."""
    labels,count=nd.label(candidate)
    keep=np.zeros(count+1,dtype=bool)
    areas=np.bincount(labels.ravel())
    for i,(rows,cols) in enumerate(nd.find_objects(labels),1):
        h,w=candidate.shape
        edge=rows.start==0 or cols.start==0 or rows.stop==h or cols.stop==w
        span=max((rows.stop-rows.start)/h,(cols.stop-cols.start)/w)
        keep[i]=edge or (areas[i]>=candidate.size*.04 and span>=.35)
    return keep[labels]


def reserve_shape(g,blend):
    """Fill a fraction of the unused envelope area, growing from the outline."""
    if not 0<=blend<=1:raise ValueError('reserve_blend must be between 0 and 1')
    outline=Polygon(g.exterior)
    if blend==0:return outline
    bounds=box(*outline.bounds)
    if blend==1 or bounds.area==outline.area:return bounds
    target=outline.area+blend*(bounds.area-outline.area)
    low,high=0,bounds.length/2
    for _ in range(20):
        radius=(low+high)/2
        expanded=outline.buffer(radius).intersection(bounds)
        if expanded.area<target:low=radius
        else:high=radius
    return Polygon(expanded.exterior)


def channels(c,ground,river_x,wet,preserve,rng):
    """Rank river-to-edge cuts by earthwork before grading or road fitting."""
    n=len(ground)
    spacing=c.size_m/(n-1)
    if c.canals not in (0,1,2) or not 16<=c.canal_width<=90:
        raise ValueError('Use 0–2 canals and a width of 16–90 m')
    mask=np.zeros_like(wet)
    for side in range(c.canals):
        options=[]
        for _ in range(22):
            y=rng.uniform(.20,.34)
            if side:y=1-y
            x=rng.uniform(.36,.58)
            row=round((1-y)*(n-1))
            sign=1 if side else -1
            # Straight reaches with two diagonal bends and a flared junction.
            path=[(river_x[row],y),(x-.09,y),(x,y+sign*.09),(x,side)]
            samples=LineString(path).segmentize(.5/n)
            a,b=np.rint(np.asarray(samples.coords)*(n-1)).astype(int).T
            axis=np.zeros_like(wet)
            axis[n-1-b,a]=True
            cost=np.maximum(0,ground[axis]-c.water_level+3)
            score=cost.mean()+.25*cost.max()+18*wet[axis].mean()+rng.uniform(0,2)
            options.append((score,axis))
        for _,axis in sorted(options,key=lambda t:t[0]):
            distance=nd.distance_transform_edt(~axis)*spacing
            edge=distance-c.canal_width/2
            if np.any(preserve & (edge<30)):continue
            cut=edge<=0
            mask|=cut
            # Lower the bed and grade a narrow apron above the waterline.
            bank=c.water_level+1+np.maximum(edge,0)*1.5
            ground[:]=np.where(cut,np.minimum(ground,c.water_level-3),
                              np.where(edge<25,np.minimum(ground,bank),ground))
            break
    return mask


def prepare(w):
    c=w.config
    s=c.size_m
    n=641
    rng=np.random.default_rng(c.seed)
    u=np.linspace(0,1,n)
    x,y=u[None,:],u[::-1,None]
    def noise(m):
        return nd.zoom(rng.uniform(-1,1,(m,m)),n/m)
    a=noise(5)+.38*noise(10)+.13*noise(21)+.045*noise(42)
    def hill(x0,y0,h,b):
        return np.exp(-((x-x0)/h)**2-((y-y0)/b)**2)
    hydro=np.random.default_rng([c.seed,907])
    channel=hydro.uniform(.14,.26)
    center=channel+hydro.uniform(.025,.066)*np.sin(hydro.uniform(5,10)*y+hydro.uniform(0,6))
    center+=.014*np.cos(hydro.uniform(12,21)*y+hydro.uniform(0,6))
    base=c.relief*(.36*a+.38+1.35*hill(.91,.93,.14,.16))
    for lo,hi in ((.64,.91),(.05,.27)):
        base-=c.relief*hydro.uniform(.85,1.55)*hill(hydro.uniform(.04,.23),hydro.uniform(lo,hi),
                                                    hydro.uniform(.09,.18),hydro.uniform(.09,.2))
    river=np.abs(x-center)
    base-=c.relief*.45*np.exp(-(river/.031)**2)
    wet=base<c.water_level
    cut=river<hydro.uniform(.006,.012)*(1+.22*np.sin(23*y))
    ground=np.where(cut,np.minimum(base,c.water_level-3),base)
    wet |= cut
    preserve=(base>c.relief*1.05)|(np.hypot(*np.gradient(base,s/(n-1)))>.19)
    preserve=reserve_mask(preserve)
    if c.mask:
        preserve |= np.array(Image.open(c.mask).convert('L').resize((n,n),Image.Resampling.NEAREST))>=128
    w.natural_water=outlines(wet,s)
    canal=channels(c,ground,center[:,0],wet,preserve,hydro)
    w.canal=outlines(canal,s)
    wet |= canal
    eligible=~(preserve|wet)
    fade=np.minimum(1,nd.distance_transform_edt(eligible)/12)
    weights=np.zeros_like(base)
    levels=np.zeros_like(base)
    for (a,b),factor in zip(HUBS,[.94,.61,.84,1.,.93,.35,.83]):
        d=np.hypot(x-a,y-b)
        strength=factor*np.exp(-(d/.176)**2)
        weights+=strength
        levels+=np.median(base[d<.08])*strength
    grade=fade*c.grading*np.minimum(1,weights)
    terrain=ground+(levels/np.maximum(weights,1e-8)-ground)*grade
    # Blend a lowered central basin and raised shoulders into the graded city.
    # Fade earthworks at water, steep ground and user protection boundaries.
    cx,cy=c.core_x,c.core_y
    works=(hill(cx+.18,cy+.1,.145,.18)+.72*hill(cx-.13,cy-.2,.14,.13)
           -hill(cx,cy,.135,.12)-.6*hill(cx+.22,cy-.14,.15,.105))
    terrain+=fade*np.maximum(c.earthworks*works,c.water_level+1-terrain)
    w.base=base
    w.terrain=np.where(preserve,base,terrain)
    w.water=outlines(wet,s)
    w.reserve=outlines(preserve,s)
    w.sensitive=w.reserve.union(w.water)
    w.grade=grade
    w.forest=outlines((noise(9)+.24*noise(31)+base/max(c.relief,1)>.98)&eligible,s).difference(w.sensitive)
