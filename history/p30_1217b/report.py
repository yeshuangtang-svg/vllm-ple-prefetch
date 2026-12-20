import json,statistics as st,random,csv,sys,hashlib
from pathlib import Path
F=Path('fixed')
def load(f):
 return list(map(json.loads,(F/f).read_text().splitlines())) if (F/f).exists() else []
def write(name,rows):
 if not rows:return
 with open(name,'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
cases=dict(long00='1x8K',long01='1x32K',long04='4x32K',long02='1x128K')
med=st.median
perf=load('perf.jsonl')
checks=load('checks.jsonl')
print('checks',len(checks),'timings including warmup',len(perf))
quality=[]
for z in checks:
 seq=z['seq']
 errs=[r for i in (0,1) for r in load('errors%d.jsonl'%i) if r['seq']==seq]
 assert errs and all(r['bit_equal'] and r['maxerr']==0 and not r['nan'] for r in errs)
 assert all(z[k] for k in ('ids_weights','tokens','sched','logits'))
 quality.append(dict(**z,rank_steps=len(errs),maxerr=max(r['maxerr'] for r in errs),maxkl=max(r['mean_kl'] for r in errs)))
write('quality.csv',quality)
groups={}
for r in perf:
 if r['rep']<0:continue
 tag=r['tag']
 rep=r['rep']
 assert r['arm'] not in groups.setdefault((tag,rep),{})
 groups[tag,rep][r['arm']]=r
results=[];raw=[]
for tag,case in cases.items():
 g=[v for (k,r),v in groups.items() if tag==k and len(v)==4]
 if not g:continue
 def clean(v):
    return all(r['quiet'] for r in v.values()) and sum(max(0,r['after'][1]-r['before'][1]-r['after'][4]+r['before'][4]) for r in v.values())<8*2**20
 def tt(z):return med(z['ttft'])
 for a in 'ABCD':
    ttft=[tt(v[a]) for v in g]
    pct=[(1-tt(v[a])/tt(v['A']))*100 for v in g]
    good=[p for p,v in zip(pct,g) if clean(v)]
    for v,p in zip(g,pct):
        r=v[a]
        w=r['workers'][0]
        raw.append(dict(case=case,rep=r['rep'],arm=a,ttft=tt(r),ms=r['ms'],pct=p,clean=clean(v),seq=r['seq'],readMiB=(r['after'][4]-r['before'][4])/2**20,schedule=v['A']['trace']==r['trace'],tokens=v['A']['output']==r['output'],pure=w[2],cpu_calls=w[3],cpu_tokens=w[4],cpu_hash_ms=w[5]*1e-6,next_ids_tokens=w[6],gpu_bypass=w[7],fallback_or_mixed=w[8]))
    rng=random.Random(20261217)
    b=sorted(med(rng.choices(pct,k=len(pct))) for _ in range(10000))
    z=dict(case=case,arm=a,n=len(g),ttft=med(ttft),pct=med(pct),lo=b[249],hi=b[9749],wins=sum(p>0 for p in pct),batch_ms=med(v[a]['ms'] for v in g),batch_pct=med((1-v[a]['ms']/v['A']['ms'])*100 for v in g),quiet_n=len(good),quiet_pct=med(good) if good else None,cpu_ms=med(v[a]['workers'][0][5]/1e6 for v in g),bypass=med(v[a]['workers'][0][7] for v in g),schedule_match=sum(v[a]['trace']==v['A']['trace'] for v in g),output_match=sum(v[a]['output']==v['A']['output'] for v in g))
    results.append(z)
    print(case,a,len(g),'%.2f %+.3f [%+.3f,%+.3f] wins=%d cpu_ms=%.2f bypass=%d'%(z['ttft'],z['pct'],z['lo'],z['hi'],z['wins'],z['cpu_ms'],z['bypass']))
write('summary.csv',results)
write('paired.csv',raw)
if (F/'complete').exists():
 assert len(checks)==20 and len(results)==16 and len(raw)==192 and len(perf)==224 and all(x['n']==12 for x in results)
