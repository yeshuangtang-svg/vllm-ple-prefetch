from results import *
import itertools
def audit():
 if not P('adapt2/complete').exists():return
 data=[]
 for j in load(P('adapt2/plan.json')):
  d=P('adapt2/runs')/j['tag']
  rr=lines(d/'raw.jsonl')
  assert (d/'ok').exists() and len(rr)==(j['pairs']+3)*len(j['arms'])
  assert all(r['same_output'] and r['same_schedule'] for r in rr)
  idx={(r['mode'],r['rep']):r for r in rr}
  for r in rr:
   if r['rep']==-3:assert all(w['captures']==w['shadow']>0 for w in r['workers'])
  for m,b in [('v2','pr'),('v2','auto'),('v2','adaptive'),('adaptive','pr'),('auto','pr')]:
   x=[idx[m,i] for i in range(j['pairs'])];y=[idx[b,i] for i in range(j['pairs'])]
   z=[ratio(v['ms'],w['ms']) for v,w in zip(x,y)]
   data.append(dict(tag=j['tag'],arm=m,ref=b,budget=j['budget'],length=j['length'],source=j['source'],batch=j['batch'],
       choice=x[0]['choice'],ref_choice=y[0]['choice'],saved=med(z),wins=sum(v>0 for v in z),
       ttft=med([ratio(v['ttft'],w['ttft']) for v,w in zip(x,y)]),
       p95=round(ratio(q95([t for r in x for t in r['ttfts']]),q95([t for r in y for t in r['ttfts']])),4)))
 save('policy_validation.csv',data)
 for k in ('pr','auto','adaptive'):
  for group in ['all','two','other']:
   g=[r for r in data if r['arm']=='v2' and r['ref']==k and (group=='all' or (r['batch']==2)==(group=='two'))]
   print(k,group,len(g),sum(r['saved']>0 for r in g),[med([r[v] for r in g]) for v in ('saved','ttft','p95')],min(r['saved'] for r in g),sum(r['choice']!=r['ref_choice'] for r in g))
if __name__=='__main__':audit()
