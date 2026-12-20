from pathlib import Path as P
import json,csv,statistics as st
from collections import defaultdict
cases=json.loads(P('history67.plan.json').read_text())
buckets=defaultdict(list)
for j in cases:
 tag=j['job']
 if j['smoke'] or not P(tag+'.done').exists():continue
 d={(int(r['rep']),r['mode']):r for r in csv.DictReader(open(tag+'.csv'))}
 for a,b in [('joint','combined')]+([('split','joint'),('prior','combined')] if j['study']=='P16' else []):
    for i in range(10):
        r=d[i,a];s=d[i,b]
        v=float(r['ms']);w=float(s['ms']);build=float(s['seed_build_ms']) if a=='joint' else 0
        bucket=(j['study'],j['length'],j['batch'],j['share'],j['edit'],j['chunk'],a,b)
        buckets[bucket].append([v,w,100*(1-w/v),build,100*(1-(w+build)/v),float(r['driver_read_bytes'])/1048576,float(s['driver_read_bytes'])/1048576])
for k,vs in buckets.items():
 print(*k,len(vs),sum(t[2]>0 for t in vs),*[round(st.median(c),3) for c in zip(*vs)])
