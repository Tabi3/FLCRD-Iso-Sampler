import math
import networkx as nx

def transit(w,grid,n):
    s=w.config.size_m
    graph=w.graph()
    main=max(nx.weakly_connected_components(graph),key=len)
    def near(x,y):return min(main,key=lambda p:math.dist(p[:2],(x,y)))
    for i,p in enumerate(sorted(main)):
        if len(graph[p])>=3:w.add(f'node:{i}','junction',[p],arms=len(graph[p]))
    for i in range(2 if w.config.underground_levels else 0):
        def rail(t):return (s*(.5+.32*math.cos(t)),s*(.38+i*.24+.22*math.sin(t)),-w.config.relief-24-i*10)
        for j in range(12):
            pts=[rail(math.tau*(j+t/10)/12) for t in range(11)]
            w.add(f'metro:{i}:{j}','metro',pts,'train',6)
            a=pts[0]
            w.add(f'station:{i}:{j}','station',[a],width=10)
            w.add(f'link:{i}:{j}','station_access',[near(*a[:2]),a],'walk',2)
    def regional(t):
        x,y=s*(.985-.11*math.sin(math.pi*t)**2),s*t
        u=min(1,max(0,(t-.09)/.3))
        return x,y,w.z(x,y)+16*u*u*(3-2*u)
    for j in range(12):
        pts=[regional((j+k/10)/12) for k in range(11)]
        w.add(f'regional:{j}','regional_train',pts,'train',6)
        if j in (1,6,10):
            w.add(f'halt:{j}','station',[pts[0]],width=10)
            w.add(f'halt_link:{j}','station_access',[near(*pts[0][:2]),pts[0]],'walk',2)
    a=near(.21*s,.31*s)
    for i,k in enumerate(w.route(a,near(.78*s,.72*s))):
        p=w.entities[k]['points']
        if p[0]!=a:p=p[::-1]
        w.add(f'tram:{i}','tram',p,'tram',2.7,host=k)
        if i%4==0:w.add(f'stop:{i}','tram_stop',[a],width=3)
        a=p[-1]
    if w.config.underground_levels:
        for j in range(6):
            y=s*(.14+.14*j)
            p=(s*.49,y,-w.config.relief-6-j*.6)
            if j:w.add(f'trunk:{j}','collector',[last,p],'walk',4)
            last=p
            q=(s*(.25 if j%2 else .7),y-.05*s,p[2]+.5)
            w.add(f'branch:{j}','sewer',[q,p],'walk',3)
            w.add(f'manhole:{j}','chamber',[p],width=5)
            b=near(*q[:2])
            foot=(*b[:2],q[2])
            w.add(f'shaft:{j}','shaft',[b,foot],'walk',2)
            w.add(f'access:{j}','access_tunnel',[foot,q],'walk',3)
            w.add(f'pipe:{j}','feeder',[(q[0],q[1]-80,q[2]+1),q],width=.6)
