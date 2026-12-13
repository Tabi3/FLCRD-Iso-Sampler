from citygen import WorldConfig
from citygen.topology import cells
from citygen.raster import Image,ImageDraw,font
from shapely import LineString,union_all
from collections import Counter
im=Image.new('RGB',(1920,800),'#112531')
d=ImageDraw.Draw(im)
d.text((50,35),'One seed, three district layouts',font=font(44,True),fill='#f3f3e9')
for k,layout in enumerate(['voronoi','quad','hybrid']):
    left=48+k*618
    d.text((left,116),['Voronoi','Fitted quads','Hybrid   /   default'][k],font=font(29,True),fill='#efc886')
    def px(p):return (left+p[0]*.195,754-p[1]*.195)
    shapes=cells(WorldConfig(layout=layout))
    for i,(f,t) in enumerate(shapes):
        pts=list(map(px,f.exterior.coords))
        color=(26,99,102) if t=='voronoi' else (53,77,101)
        d.polygon(pts,fill=tuple(u+(i*7%4)*5 for u in color))
        d.line(pts,fill='#cfdbd7',width=3)
    adj=Counter(p for g in union_all([c.exterior for c,t in shapes],grid_size=.01).geoms for p in (g.coords[0],g.coords[-1]))
    for p,v in adj.items():
        if min(*p,3000-p[0],3000-p[1])>2 and v in [3,5]:
            x,y=px(p)
            d.ellipse((x-7,y-7,x+7,y+7),fill='#72edc5' if v==3 else '#ff8165',outline='#112531',width=2)
d.text((1850,64),'Mint   3 arms      /      Coral   5 arms',anchor='rm',font=font(24),fill='#dbe2df')
im.save('comparison.png')
