"""Contact sheet for the registered PNG overlays."""
from pathlib import Path
from PIL import Image,ImageDraw
from citygen.raster import font
import sys
root=Path(sys.argv[1] if len(sys.argv)>1 else 'sample')
canvas=Image.new('RGB',(1560,1190),'#102635')
d=ImageDraw.Draw(canvas)
d.text((45,32),'City layers    /    Highway corridor',font=font(38,True),fill='white')
for i,(name,keys) in enumerate([
    ('01   Ground streets',['ground']),
    ('02   Highway and frontage',['highway']),
    ('03   Skyway and branches',['skyway']),
    ('04   Loading streets',['podiums']),
    ('05   Terraces and ramps',['terraces','deck_ramp']),
    ('06   Rail and metro',['regional_train','express','metro_a','metro_b','tram'])]):
    x=45+i%3*501
    y=110+i//3*534
    d.text((x,y),name,font=font(24,True),fill='#cce9e4')
    base=Image.open(root/'ground.png').convert('RGB')
    base=Image.blend(Image.new('RGB',base.size,'#566e78'),base,.18)
    for k in keys:
        layer=Image.open(root/'levels'/(k+'.png')).convert('RGBA')
        base.paste(layer,(0,0),layer)
    canvas.paste(base.resize((467,467),Image.Resampling.LANCZOS),(x,y+40))
canvas.save(root/'layers.png')
