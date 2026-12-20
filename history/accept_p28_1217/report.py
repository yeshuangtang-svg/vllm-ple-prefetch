import json,csv,collections,itertools,numpy as np
from pathlib import Path as P
def read(name):return [json.loads(x) for x in P(name).read_text().splitlines()]
def save(name,rows):
 with open(name,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rng=np.random.default_rng(1217)
summary=[]
pairs=[]
for group,arms in [('short',['pr','native','guarded']),('long',['pr','native'])]:
 jobs={x['tag']:x for x in json.loads(P(group+'/plan.json').read_text()) if not x['tag'].startswith('smoke')}
 t=read(group+'/timings.jsonl')
 f=[x for x in t if x['rep']>=0 and x['tag'] in jobs]
 io={(x['tag'],x['rep']):x for x in read(group+'/io.jsonl')}
 assert len(jobs)*30*len(arms)==len(f)
 rows={(x['tag'],x['rep'],x['arm']):x for x in f}
 assert len(rows)==len(f)
 print(group,'shadow checks',sum(w['checks'] for x in t if x['rep']==-3 and x['tag'] in jobs for w in x['workers']))
 for j in jobs:
  assert collections.Counter(tuple(sorted(arms,key=lambda m:rows[j,i,m]['epoch'])) for i in range(30))==collections.Counter({p:30//(6 if group=='short' else 2) for p in itertools.permutations(arms)})
 for base,arm in [('pr','native')]+([('pr','guarded'),('native','guarded')] if group=='short' else []):
  subset=[]
  for tag,j in jobs.items():
   for i in range(30):
    a,b=rows[tag,i,base],rows[tag,i,arm]
    w=b['workers'][0]
    pair=dict(group=group,tag=tag,base=base,arm=arm,rep=i,batch=j['batch'],length=j['length'],clean=io[tag,i]['clean'],same_steps=a['workers'][0]['calls']==w['calls'],first=a['epoch']<b['epoch'],match=sum(x==y for x,y in zip(a['digests'],b['digests'])),exact=w['exact'],partial=w['partial'],issued=w['issued'],actual_rows=w['hit_rows'])
    for key in ['ms','ttft','itl','readMiB']:
     def val(x):
      if key=='itl':return np.median(x['itl'])
      if key=='readMiB':return (x['disk1'][4]-x['disk0'][4])/2**20
      return x[key]
     pair[key+'_base']=val(a);pair[key+'_candidate']=val(b)
     pair[key]=100*(1-val(b)/val(a)) if val(a) else np.nan
    subset.append(pair);pairs.append(pair)
  def summarize(label,sub):
   stats=dict(group=group,base=base,candidate=arm,selection=label,n=len(sub),match=sum(x['match'] for x in sub),requests=sum(x['batch'] for x in sub))
   for key in ['ms','ttft','itl','readMiB']:
    vals=np.array([x[key] for x in sub])
    stats[key+'_gain']=round(np.nanmedian(vals),3)
    stats[key+'_wins']=int((vals>0).sum())
    stats[key+'_base']=round(np.median([x[key+'_base'] for x in sub]),2)
    stats[key+'_candidate']=round(np.median([x[key+'_candidate'] for x in sub]),2)
    if key in ['ttft','ms']:
     by=collections.defaultdict(list)
     for x in sub:by[x['tag']].append(x[key])
     v=list(map(np.median,by.values()))
     stats[key+'_cases_won']=int(sum(t>0 for t in v))
     if len(v)==1:v=vals
     stats[key+'_unit_med']=round(np.median(v),3)
     stats[key+'_lo'],stats[key+'_hi']=np.round(np.percentile(np.median(rng.choice(v,(10000,len(v))),axis=1),[2.5,97.5]),3)
   for k in ['exact','partial','issued']:stats[k]=sum(x[k] for x in sub)
   summary.append(stats)
  if group=='short':
   for name,func in [('all',lambda x:True),('clean',lambda x:x['clean']),('512',lambda x:x['length']==512),('gt512',lambda x:x['length']>512),('same_steps',lambda x:x['same_steps'])]:
    summarize(name,[x for x in subset if func(x)])
  else:
   for tag in jobs:
    z=[x for x in subset if x['tag']==tag]
    summarize(tag,z)
    for name,func in [('clean',lambda x:x['clean']),('AB',lambda x:x['first']),('BA',lambda x:not x['first'])]:
     summarize(tag+name,[x for x in z if func(x)])
    def selfmatch(m):
     ds=[rows[tag,i,m]['digests'] for i in range(30)]
     return round(np.mean([a==b for p,q in itertools.combinations(ds,2) for a,b in zip(p,q)])*100,1)
    print('repeat matches %',tag,selfmatch('pr'),selfmatch('native'))
save('paired.csv',pairs)
save('results.csv',summary)
for r in summary:
 if 'AB' not in r['selection'] and 'BA' not in r['selection']:print(*[r[k] for k in ['selection','base','candidate','n','ms_gain','ms_wins','ms_cases_won','ttft_gain','ttft_wins','ttft_cases_won','itl_gain','exact','partial','issued','match','requests']])
q=read('fixed/quality.jsonl')
runs={x['seq']:x for x in read('fixed/runs.jsonl')}
for rank in [0,1]:
 steps=collections.defaultdict(list)
 ids={};bad=0
 for seq,k,*v in read(f'fixed/steps{rank}.jsonl'):
  steps[seq,k].append(v)
  if k=='rows':
   bad+=int(ids.setdefault(v[1],v[2])!=v[2])
 print('rank',rank,'same ID different weights',bad,'unique',len(ids))
print('checked fixed',sum(w[2] for x in runs.values() for w in x['workers']))
for x in q:
 for k in ['logits','rows']:
  a,b=[steps[i,k] for i in (x['ref'],x['seq'])]
  x['first_'+k]=next((i+1 for i,(u,v) in enumerate(itertools.zip_longest(a,b)) if u!=v),0)
 if x['first_rows'] and not x['first_logits']:
  n=x['first_rows']-1
  print('rows only',x['case'],x['arm'],x['rep'],n+1,a[n][0],sum(i[1] for i in runs[x['ref']]['trace'][n]),a[n][1]==b[n][1])
save('quality_audit.csv',q)
for n in [0,1,2]:
 for name,cond in [('short',lambda x:x['case']<8),('long',lambda x:x['case']>=8 and not x['stable']),('stable',lambda x:x['stable'])]:
  z=[x for x in q if x['arm']==n and cond(x)]
  print(n,name,len(z),[sum(x[k] for x in z) for k in ('schedule','rows','logits','tokens')],[(x['first_logits'],x['first_rows']) for x in z if not x['logits']])
