import argparse
from citygen import World, WorldConfig
from citygen.raster import render
from dataclasses import asdict
from pathlib import Path
p=argparse.ArgumentParser()
for k,v in asdict(WorldConfig()).items():p.add_argument('--'+k.replace('_','-'),type=type(v),default=v)
p.add_argument('--out',default='sample')
p.add_argument('--pixels',type=int,default=1536)
p.add_argument('--export-scene',action='store_true')
args=vars(p.parse_args())
scene=args.pop('export_scene')
root=Path(args.pop('out'))
root.mkdir(exist_ok=True,parents=True)
n=args.pop('pixels')
w=World.create(WorldConfig(**args)).plan_region()
mid=int(w.config.size_m/w.config.tile_size_m/2)
for x in (mid-1,mid):
    for y in (mid-1,mid):w.generate_tile(x,y)
for f in list(w.select()):
    if f['kind']=='plot' and f['surface']:w.generate_interiors(f['id'][5:])
for f in list(w.select()):
    if f['kind']=='building' and not f['surface'] and 'entrance' in f:
        w.generate_interiors(f['id'])
        break
w.save(root/'sample.citydb')
if scene:w.export_blender(root/'scene.json')
print(w.validate())
print(render(w,root,n))
