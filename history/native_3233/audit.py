import numpy as np, json, statistics as st,csv
from pathlib import Path as P
from collections import Counter
med=st.median
rng=np.random.default_rng(20261217)
def ci(a):
 z=np.array(a).reshape(30,12)
 v=np.median(z,axis=1)
 return np.round([np.median(v),*np.percentile(np.median(rng.choice(v,(20000,30)),axis=1),[2.5,97.5])],3)
assert (P('p28/plan.json').read_bytes()==P('p27/plan.json').read_bytes())
for lab in ['p28','p27']:
 d=P(lab)
 js=json.loads((d/'plan.json').read_text())[:30]
 R=[json.loads(x) for x in (d/'timings.jsonl').read_text().splitlines() if 'serve' in x]
 T={(r['tag'],r['rep'],r['arm']):r for r in R}
 assert len(R)==len(T)==900
 print(lab,'check calls',sum(w['checks'] for r in R if r['rep']==-3 for w in r['workers']), 'direct',all(w['direct'] for r in R for w in r['workers']))
 assert all(w['checks']==w['calls']>0 for r in R if r['rep']==-3 for w in r['workers'])
 A=[]
 H=Counter()
 for j in js:
  for i in range(12):
   a,b=[T[j['tag'],i,x] for x in ['pr',lab]]
   assert len(a['digests'])==len(b['digests'])==j['batch']
   assert (a['epoch']<b['epoch'])==(i%2==0)
   w=b['workers'][0]
   H.update({k:w[k] for k in ['exact','partial','issued','hit_rows','submitted','miss_rows','calls'] if k in w})
   x=dict(case=j['tag'],rep=i,arrival=j['arrival'],batch=j['batch'],length=j['length'],mode=w['mode'],used=int(w['hit_rows']>0),concurrent=int(a['concurrent'] and b['concurrent']),same_steps=int(a['workers'][0]['calls']==w['calls']),same=sum(p==q for p,q in zip(a['digests'],b['digests'])))
   for key in ['ms','ttft','itl','ttft95']:
    def val(r):
     if key=='itl':return med(r['itl'])
     if key=='ttft95':return np.percentile(r['ttfts'],95)
     return r[key]
    x['base_'+key]=val(a)
    x['opt_'+key]=val(b)
    x[key]=100*(1-val(b)/val(a))
   A.append(x)
 with (d/'pairs.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=A[0].keys());writer.writeheader();writer.writerows(A)
 print(H,'output',sum(r['same'] for r in A),sum(r['batch'] for r in A),'used',sum(r['used'] for r in A),'modes',Counter(r['mode'] for r in A),'shared',sum(r['concurrent'] for r in A))
 for k in ['ms','ttft','itl','ttft95']:
  a=[r[k] for r in A]
  v=np.median(np.array(a).reshape(30,12),axis=1)
  print(k,'pair med/win',round(med(a),3),sum(t>0 for t in a),'case med CI/wins',ci(a),sum(v>0),'sum saving',round(100*(1-sum(r['opt_'+k] for r in A)/sum(r['base_'+k] for r in A)),2))
 for k in ['arrival','batch','used','same_steps','mode']:
  for value in sorted(set(r[k] for r in A)):
   g=[r for r in A if r[k]==value]
   print(k,value,len(g),*[round(med(r[p] for r in g),2) for p in ['ms','ttft']],sum(r['ms']>0 for r in g))
 for band in ['ms','ttft']:
  vals=sorted([(round(med(r[band] for r in A if r['case']==j['tag']),2),j['tag'][-3:]) for j in js])
  print(band,vals[:4],vals[-4:])
 for arm in ['pr',lab]:
  z=[r for r in R if r['rep']>=0 and r['arm']==arm]
  print(arm,'overall P50/95 TTFT ITL',*(np.round(np.percentile([v for r in z for v in r[k]],[50,95]),2) for k in ['ttfts','itl']))
  print('repeat matching',sum(x==y for j in js for i in range(0,12,2) for x,y in zip(T[j['tag'],i,arm]['digests'],T[j['tag'],i+1,arm]['digests'])))
import itertools
for lab in ['p28','p27']:
 d=P(lab)
 T={(r['tag'],r['rep'],r['arm']):r for r in map(json.loads,(d/'timings.jsonl').read_text().splitlines()) if r['rep']>=0 and r['tag'].startswith('serve')}
 for x,y in [('pr','pr'),('pr',lab),(lab,lab)]:
  matches=[]
  for j in js:
   for i,k in (itertools.combinations(range(12),2) if x==y else [(i,i) for i in range(12)]):
    matches.extend(a==b for a,b in zip(T[j['tag'],i,x]['digests'],T[j['tag'],k,y]['digests']))
  print(lab,x,y,'digest',sum(matches),len(matches),round(100*sum(matches)/len(matches),2))
 for subset in ['512','longer','AB','BA']:
  trials=[(T[j['tag'],i,'pr'],T[j['tag'],i,lab]) for j in js for i in range(12) if {'512':j['length']==512,'longer':j['length']>512,'AB':i%2==0,'BA':i%2==1}[subset]]
  print(lab,subset,len(trials),'batch and TTFT saving',*[round(med(100*(1-b[k]/a[k]) for a,b in trials),3) for k in ['ms','ttft']])
