from citygen import *
from collections import Counter
for seed,mode in [(42,'quad'),(42,'voronoi'),(5,'hybrid'),(7,'hybrid'),(73,'hybrid')]:
 try:
    w=World.create(WorldConfig(seed=seed,layout=mode)).plan_region()
    print(seed,mode,w.validate(),Counter(a['kind'] for a in w.select())['deck'],flush=True)
 except Exception as e:
    raise
