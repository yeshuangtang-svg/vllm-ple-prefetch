import json,sys,itertools,csv,math
from pathlib import Path as P
import numpy as np
def lines(p):
 return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []
def metrics(pa,pb,a,b):
 shp=a['shape']
 assert shp==b['shape'] and a['dtype']==b['dtype']
 def read(p,r):
  with p.open('rb') as f:
   f.seek(r['at'])
   return np.fromfile(f,dtype=np.float32,count=math.prod(shp)).reshape(shp)
 u=read(pa,a);v=read(pb,b)
 assert not (a['nan'] or b['nan'])
 valid=np.isfinite(u)&np.isfinite(v)
 err=np.abs(u[valid]-v[valid]).max(initial=0)
 changed=int(np.count_nonzero((u!=v)&~valid))
 kl=0.0
 for x,y in zip(u,v):
  ok=np.isfinite(x)&np.isfinite(y)
  if not ok.any():continue
  def lp(q):
   z=q[ok].astype(np.float64);z-=z.max()
   return z-np.log(np.exp(z).sum())
  p,q=lp(x),lp(y)
  kl=max(kl,float(np.sum(np.exp(p)*(p-q))))
 return float(err),changed,kl
def compare(a,b,t,ref_t):
 r=dict(ref=a,candidate=b,case=t,reference_case=ref_t)
 x,y=P(a),P(b)
 out1=json.loads((x/(ref_t+'.json')).read_text());out2=json.loads((y/(t+'.json')).read_text())
 r.update(tokens=[v['tokens'] for v in out1]==[v['tokens'] for v in out2],top5=out1==out2,
  schedule=True,rows=True,logits=True,first_row=None,first_logits=None,maxerr=0.,invalid_changed=0,kl_max=0.,hits=[],counts=[],stable=[],eio=[])
 for rank in range(2):
  f=x/(ref_t+f'.{rank}.');g=y/(t+f'.{rank}.')
  def get(p,s):return lines(P(str(p)+s+'.jsonl'))
  if b.startswith('p28_'):assert get(g,'direct'), 'direct reader never called'
  rows1,rows2=get(f,'rows'),get(g,'rows')
  l1,l2=get(f,'logits'),get(g,'logits')
  assert rows1 and rows2 and l1 and l2,(str(f),len(rows1),len(rows2),len(l1),len(l2))
  r['counts'].append([len(rows1),len(rows2),len(l1),len(l2)])
  r['schedule'] &= [v['n'] for v in l1]==[v['n'] for v in l2]
  r['rows'] &= rows1==rows2
  r['logits'] &= l1==l2
  r['hits'].append(sum(i-j for i,j in get(g,'hits')))
  r['stable'].append([len(get(z,'stable')) for z in (f,g)])
  r['eio'].append(len(get(g,'injected')))
  if not r['first_row']:r['first_row']=next((i+1 for i,(u,v) in enumerate(itertools.zip_longest(rows1,rows2)) if u!=v),None)
  for step,(u,v) in enumerate(itertools.zip_longest(l1,l2),1):
   if u==v and not u['nan']:continue
   if not r['first_logits']:r['first_logits']=step
   if u is None or v is None or u['shape']!=v['shape']:continue
   err,bad,kl=metrics(P(str(f)+'raw'),P(str(g)+'raw'),u,v)
   r['maxerr']=max(r['maxerr'],err)
   r['kl_max']=max(r['kl_max'],kl)
   r['invalid_changed']+=bad
 assert all(q[2]>=8 and q[3]>=8 for q in r['counts']),r
 if a.endswith('stable'):assert min(min(z) for z in r['stable'])>0,r
 if b.startswith('p28_') and t.startswith(('long01','long02')):assert min(r['hits'])>0,r
 if b in ('fault_stable','fault128_stable'):assert min(r['eio'])>0,r
 r['exact']=all(r[k] for k in ['tokens','top5','schedule','rows','logits'])
 return r
rows=[]
for mode in ['stable','native']:
 for tag in ['long01','long02','long00','long04']:
  for i in range(3 if tag in ('long01','long02') else 1):
   t=f'{tag}_{i}'
   checks=[('base_'+mode,'p28_'+mode,t)]
   if i:checks +=[(a+'_'+mode,a+'_'+mode,tag+'_0') for a in ('base','p28')]
   if not i and mode=='stable' and tag in ('long01','long02'):checks.append(('base_stable','fault_stable' if tag=='long01' else 'fault128_stable',t))
   for a,b,first in checks:
    try:r=compare(a,b,t,first)
    except Exception as e:r=dict(ref=a,candidate=b,case=t,exact=False,error=str(e)[:600])
    rows.append(r)
    print(a,b,t,r['exact'],r.get('first_logits'),r.get('error','')[:100])
P('quality.json').write_text(json.dumps(rows,indent=2))
with open('quality.csv','w',newline='') as f:
 w=csv.DictWriter(f,sorted(set().union(*(x.keys() for x in rows))))
 w.writeheader();w.writerows(rows)
assert all(x['exact'] for x in rows if x['ref'].endswith('stable'))
assert all(x.get('exact') for x in rows if x['ref'].endswith('native')), 'native strict equality failed: inspect paired histories and baseline repeats'
