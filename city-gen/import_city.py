import bpy,sys,json,os,math
from mathutils import Vector,Euler
args=sys.argv[sys.argv.index('--')+1:]
groups={}
colors={'road':'374556','upper_street':'f5ce7e','deck':'60778e','tram':'ff6842','building':'e1c6a5','plot':'a8afae','protected':'276356','forest':'448964','park':'9abf73','stadium':'bd6657','arena':'bd6657','regional_train':'ef8c43','metro':'f24e6e','deck_ramp':'f3be67'}
def link(obj,k):
    if k not in groups:
        groups[k]=bpy.data.collections.new(k)
        bpy.context.scene.collection.children.link(groups[k])
    groups[k].objects.link(obj)
    rgb=bytes.fromhex(colors.get(k,'5494ae'))
    obj.color=tuple((x/255)**2.2 for x in rgb)+(1,)
def mesh(name,pts,faces,k):
    data=bpy.data.meshes.new(name)
    data.from_pydata(pts,[],faces)
    obj=bpy.data.objects.new(name,data)
    link(obj,k)
    return obj
colors.update(service='ffae53',sky_link='ea7040',skyway='ba4a81',support='aa694a',express='2da9d0',riser='116067',deck='188383',water='266891',terrain='aeb9a4',upper_street='ffcd78')
for f in json.load(open(args[0])):
    k=f['kind']
    name=f['id']
    pts=f['points']
    n=len(pts)
    if k=='terrain':
        m=f['cols']
        obj=mesh(name,pts,[(i,i+1,i+m+1,i+m) for i in range(n-m) if (i+1)%m],k)
    elif f.get('polygon'):
        faces=f.get('faces',[list(range(n))])
        if 'hole' in f:
            pts+=f['hole']
            faces=[[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]
        elif f['height']:
            pts+=[(x,y,z+f['height']) for x,y,z in pts]
            faces.append(list(range(n,n*2)))
            faces.extend([[i,i+n,(i+1)%n+n,(i+1)%n] for i in range(n)])
        obj=mesh(name,pts,faces,k)
        if k=='plot' and not f.get('occupied',True):obj.color=(.34,.42,.24,1)
        if k in ('cell','alignment','protected_bounds'):obj.hide_viewport=True; obj.hide_render=True
        if f.get('detailed'):obj.display_type='WIRE'
        if k=='deck':
            solid=obj.modifiers.new('Deck slab','SOLIDIFY')
            solid.thickness=f.get('thickness',2)
            solid.offset=-1 if obj.data.polygons[0].normal.z>0 else 1
        if k=='room':
            for i in range(4):
                a,b=Vector(pts[i]),Vector(pts[(i+1)%4])
                up=Vector((0,0,3.15))
                spans=[(a,b)] if i!=3 else [(a,a.lerp(b,.34)),(a.lerp(b,.66),b)]
                for l,r in spans:mesh(name+'/wall',[l,r,r+up,l+up],[[0,1,2,3]],'walls')
    elif n==1:
        obj=bpy.data.objects.new(name,None)
        obj.location=pts[0]
        obj.empty_display_size=max(1,f['width']/2)
        link(obj,k)
    else:
        data=bpy.data.curves.new(name,'CURVE')
        data.dimensions='3D'
        data.bevel_depth=f['width']/2 if k in ('support','bent') else min(1.3,f['width']/2)
        if k in ('road','deck_ramp','upper_street','express','skyway','sky_link','service'):
            ribbon=[]
            for j,p in enumerate(pts):
                d=Vector(pts[min(j+1,n-1)])-Vector(pts[max(j-1,0)])
                side=Vector((d.y,-d.x,0)).normalized()*f['width']/2
                ribbon.extend([Vector(p)-side,Vector(p)+side])
            strip=mesh(name+'/surface',ribbon,[(i,i+1,i+3,i+2) for i in range(0,2*n-2,2)],k)
            if k in ('deck_ramp','express','sky_link','skyway'):
                strip.modifiers.new('Deck beam','SOLIDIFY').thickness=1
            data.bevel_depth=.1
        data.bevel_resolution=0
        spline=data.splines.new('BEZIER')
        spline.bezier_points.add(n-1)
        for p,co in zip(spline.bezier_points,pts):
            p.co=co
            p.handle_left_type=p.handle_right_type='VECTOR'
        obj=bpy.data.objects.new(name,data)
        link(obj,k)
        if k in ('collector','sewer','access_tunnel'):
            data.bevel_depth=.06
            a,b=map(Vector,pts)
            side=(b-a).cross(Vector((0,0,1))).normalized()
            r=f['width']/2
            section=[(-r,0),(-r,2),(-r*.65,2.65),(0,3),(r*.65,2.65),(r,2),(r,0)]
            mesh(name+'/lining',[p+side*u+Vector((0,0,h)) for p in (a,b) for u,h in section],
                 [(i,i+7,(i+1)%7+7,(i+1)%7) for i in range(7)],'lining')
    for key,v in f.items():
        if isinstance(v,(int,float,str)):obj[key]=v
for area in bpy.context.screen.areas:
    if area.type=='VIEW_3D':
        space=area.spaces.active
        space.clip_end=30000
        space.overlay.show_overlays=False
        space.shading.color_type='OBJECT'
        view=space.region_3d
        view.view_location=(1500,1500,0)
        view.view_distance=3200
        view.view_rotation=Euler((.42,0,-.15)).to_quaternion()
        view.view_perspective='ORTHO'
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args[1]),compress=True)
