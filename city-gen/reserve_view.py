"""Compare the northeast reserve on three complete seed 42 street plans."""
from pathlib import Path
import sys
from PIL import Image,ImageDraw
from citygen import World,WorldConfig
from citygen.raster import font

root=Path(sys.argv[1] if len(sys.argv)>1 else 'sample')
root.mkdir(exist_ok=True,parents=True)
out=Image.new('RGB',(1660,708),'#102632')
d=ImageDraw.Draw(out)
d.text((36,23),'Reserve shape   /   Northeast district',font=font(36,True),fill='white')
for i,(blend,label) in enumerate([(0.,'Terrain outline'),(.35,'Blended setback'),(1.,'Full rectangle')]):
    w=World.create(WorldConfig(reserve_blend=blend)).plan_region()
    report=w.validate()
    if report['errors']:raise ValueError(report)
    tile=Image.new('RGB',(512,512),'#304955')
    pen=ImageDraw.Draw(tile)
    for kind,col in [('protected_bounds','#bbdf9b'),('protected','#75ab7f'),
                     ('road','#c1d6d7'),('regional_train','#ffad68')]:
        for f in w.select():
            if f['kind']!=kind:continue
            pts=[((x-2100)*512/900,(3000-y)*512/900) for x,y,z in f['points']]
            if f.get('polygon'):pen.polygon(pts,fill=col)
            else:pen.line(pts,fill=col,width=max(2,round(f['width']*.57)),joint='curve')
    x=36+i*538
    d.text((x,86),f'{blend:.0%}    {label}',fill='white',font=font(25,True))
    out.paste(tile,(x,130))
for x,label,color in [(36,'Protected terrain','#75ab7f'),(445,'Added setback','#bbdf9b'),(855,'Roads','#c1d6d7'),(1220,'Regional rail','#ffad68')]:
    d.rectangle((x,665,x+20,685),fill=color)
    d.text((x+32,661),label,font=font(22),fill='white')
out.save(root/'reserves.png')
