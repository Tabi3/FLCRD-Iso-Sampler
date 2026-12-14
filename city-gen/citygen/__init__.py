from dataclasses import dataclass,asdict
from types import SimpleNamespace
from pathlib import Path
import sqlite3,json,math
import networkx as nx

@dataclass
class WorldConfig:
    seed:int=42
    size_m:int=3000
    tile_size_m:int=250
    max_city_levels:int=3
    underground_levels:int=2
    floors:int=4
    block:float=100
    relief:float=23
    layout:str="hybrid"
    distortion:float=.24
    poles:int=3
    cells:int=7
    local_highways:int=1
    grading:float=.86
    deck_height:float=20
    core_x:float=.52
    core_y:float=.51
    core_falloff:float=6.0
    min_bearing:float=.38
    max_reach:float=36
    terraces:int=1
    fringe_vacancy:float=.65
    fringe_lot_scale:float=2.4
    earthworks:float=5
    deck_scale:float=1.0
    sites:int=6
    deck_variation:float=16
    canals:int=1
    canal_width:float=32
    platform_cells:int=0
    mask:str=""
    reserve_blend:float=.35
    water_level:float=-9.0
    alleys:float=.19

class World:
    def __init__(self,c):
        self.config=c
        self.entities={}
    @classmethod
    def create(cls,config=None):
        return cls(config or WorldConfig())
    def z(self,x,y):
        if not hasattr(self,"terrain"):
            from .terrain import prepare
            prepare(self)
        n=len(self.terrain)-1
        return float(self.terrain[max(0,min(n,round(n*(1-y/self.config.size_m)))),max(0,min(n,round(x*n/self.config.size_m)))])
    def add(self,key,kind,pts,mode='',width=0,height=0,**attrs):
        pts=[tuple(round(float(v),4) for v in (p if len(p)==3 else (*p,self.z(*p)))) for p in pts]
        x,y,z=zip(*pts)
        b=[min(x)-width/2,min(y)-width/2,max(x)+width/2,max(y)+width/2]
        self.entities[key]=dict(id=key,kind=kind,points=pts,mode=mode,width=width,height=height,bounds=b,**attrs)
    def select(self,bounds=None):
        for f in self.entities.values():
            a,b,c,d=f['bounds']
            if not bounds or (a<=bounds[2] and b<=bounds[3] and c>=bounds[0] and d>=bounds[1]):yield f
    def plan_region(self):
        from .planning import plan
        if not self.entities:plan(self)
        return self
    def graph(self,mode='walk'):
        g=nx.MultiDiGraph()
        for k,f in self.entities.items():
            if mode not in f['mode'].split():continue
            p=f['points']
            a,b=tuple(p[0]),tuple(p[-1])
            d=sum(math.dist(u,v) for u,v in zip(p,p[1:]))
            g.add_edge(a,b,key=k,weight=d)
            if not f.get('oneway') or mode=='walk':g.add_edge(b,a,key=k,weight=d)
        return g
    def route(self,start,end,mode='walk'):
        g=self.graph(mode)
        try:p=nx.shortest_path(g,tuple(round(v,4) for v in start),tuple(round(v,4) for v in end),weight='weight')
        except (nx.NetworkXNoPath,nx.NodeNotFound):return None
        return [min(g[a][b],key=lambda k:g[a][b][k]['weight']) for a,b in zip(p,p[1:])]
    def generate_tile(self,x,y,detail='buildings'):
        from .development import build
        self.plan_region()
        s=self.config.tile_size_m
        bounds=x*s,y*s,(x+1)*s,(y+1)*s
        if detail!='streets':
            for f in list(self.select(bounds)):
                if f['kind']=='plot':build(self,f,detail=='interiors')
        return SimpleNamespace(bounds=bounds,entities=list(self.select(bounds)))
    def generate_interiors(self,building_id):
        from .development import build
        return build(self,self.entities['plot:'+str(building_id).removeprefix('building:')],True)
    def validate(self):
        g=self.graph()
        from shapely import Polygon,LineString,union_all
        bounds=union_all([Polygon(f['points']) for f in self.select() if f['kind']=='protected_bounds'])
        errors=[]
        for f in self.select():
            if f['kind'] in ('road','skyway','deck_ramp','sky_link','service','upper_street',
                             'tram','regional_train','express') and LineString(f['points']).distance(bounds)<=f['width']/2:
                errors.append(f['id']+' intersects a reserve')
            if f['kind']=='room' and not nx.has_path(g,tuple(round(v,4) for v in f['center']),tuple(round(v,4) for v in self.entities[f['building']]['entrance'])):errors.append(f['id'])
        return dict(errors=errors,entities=len(self.entities),walk_components=nx.number_weakly_connected_components(g))
    def save(self,path):
        if getattr(self,'partial',False):raise ValueError('Partial load')
        with sqlite3.connect(path) as db:
            db.executescript('CREATE TABLE IF NOT EXISTS meta(data); CREATE TABLE IF NOT EXISTS features(id TEXT UNIQUE,data); CREATE VIRTUAL TABLE IF NOT EXISTS spatial USING rtree(i,x0,x1,y0,y1,z0,z1);')
            for t in ('meta','features','spatial'):db.execute('DELETE FROM '+t)
            db.execute('INSERT INTO meta VALUES(?)',(json.dumps(asdict(self.config)),))
            for k,f in sorted(self.entities.items()):
                i=db.execute('INSERT INTO features VALUES(?,?)',(k,json.dumps(f))).lastrowid
                a,b,c,d=f['bounds']
                z=[p[2] for p in f['points']]
                db.execute('INSERT INTO spatial VALUES(?,?,?,?,?,?,?)',(i,a,c,b,d,min(z),max(z)+f['height']))
    @classmethod
    def load(cls,path,bounds=None):
        with sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True) as db:
            w=cls(WorldConfig(**json.loads(db.execute('SELECT data FROM meta').fetchone()[0])))
            w.partial=bounds is not None
            w.entities={k:json.loads(f) for k,f in db.execute('SELECT id,data FROM features JOIN spatial ON features.rowid=i WHERE x1>=? AND y1>=? AND x0<=? AND y0<=?',bounds or (-1e9,-1e9,1e9,1e9))}
            return w
    def export_blender(self,path='scene.json',bounds=None,include_interiors=True):
        from shapely import Polygon,constrained_delaunay_triangles
        data=[]
        for f in self.select(bounds):
            if f.get('inside') and not include_interiors:continue
            if f['kind']=='deck':
                coords=f['points']
                holes=f['holes']
                points=coords+sum(holes,[])
                idx={tuple(p[:2]):i for i,p in enumerate(points)}
                mesh=constrained_delaunay_triangles(Polygon(coords,holes))
                f=dict(f,points=points,faces=[[idx[tuple(p[:2])] for p in list(t.exterior.coords)[:3]] for t in mesh.geoms])
            if 'passage' in f:
                # Leave a clear loading tunnel in the lower storeys only.
                g=Polygon([v[:2] for v in f['points']]).difference(Polygon(f['passage']))
                h=f['passage_height']
                base=f['points'][0][2]
                for i,foot in enumerate(getattr(g,'geoms',[g])):
                    if foot.area>.01:
                        data.append(dict(f,id=f"{f['id']}/foot{i}",
                                         points=[(x,y,base) for x,y in list(foot.exterior.coords)[:-1]],height=h-base))
                f=dict(f,points=[(x,y,h) for x,y,_ in f['points']],height=f['roof']-h)
            data.append(f)
        if bounds is None:
            n=200
            step=self.config.size_m/n
            data.append(dict(id='terrain',kind='terrain',width=0,height=0,cols=n+1,
                        points=[(i*step,j*step,self.z(i*step,j*step)) for j in range(n+1) for i in range(n+1)]))
        Path(path).write_text(json.dumps(data))
