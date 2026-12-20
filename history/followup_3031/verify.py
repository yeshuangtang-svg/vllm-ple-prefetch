"""Rebuild the two serving comparisons and the offline paired test. Exclude warmups and all diagnostic trials."""
from results import *
from collections import defaultdict
from itertools import combinations
import random
def ci(xs):
 r=random.Random(66941)
 v=sorted(st.median(r.choices(xs,k=len(xs))) for _ in range(5000))
 return [round(v[x],3) for x in (124,4874)]
def analyze():
 report()
 summary=[]
 for name in ['serving','confirm']:
  D=P(name)
  if not (D/'complete').exists():continue
  specs=[j for j in load(D/'plan.json') if not j['tag'].startswith('smoke')]
  a=lines(D/'timings.jsonl')
  formal=[x for x in a if x['rep']>=0 and x['tag'].startswith('serve')]
  assert len(formal)==len(specs)*36
  info={'set':name,'timings':len(formal),'requests':sum(len(x['digests']) for x in formal)}
  for x in a:
   assert all(w['direct'] and not w['failed'] and w['calls'] and w['seq']==x['workers'][0]['seq'] for w in x['workers'])
   if x['rep']==-3:assert all(w['checks']==w['calls'] for w in x['workers'])
  info['independent_checks']=sum(w['checks'] for x in a for w in x['workers'])
  info['partial_hits_rank0']=sum(x['workers'][0]['partial'] for x in formal if x['arm']=='partial')
  info['partial_checks_rank0']=sum(x['workers'][0]['partial'] for x in a if x['arm']=='partial' and x['rep']==-3)
  info['issued_rank0']=sum(x['workers'][0]['issued'] for x in formal if x['arm']=='partial')
  info['active_concurrent67']=sum(x['parallel67'] for x in formal)
  check_trace=name=='confirm'
  if check_trace:
   trace=defaultdict(list)
   for seq,step in map(json.loads,(D/'trace.jsonl').read_text().splitlines()):trace[seq].append(step)
   controls=[x for x in a if x['rep']==-3 and x['tag'].startswith('serve')]
   match=defaultdict(list)
   for x in controls:
    seq=x['workers'][0]['seq']
    t=trace[seq]
    assert t and len(t)==x['workers'][0]['calls'],(seq,len(t),x['workers'])
    match[(x['tag'],json.dumps(t))].append(x)
   stats=collections.Counter()
   for v in match.values():
    for u,w in combinations(v,2):
     if {u['arm'],w['arm']}!={'pr','partial'} and not u['arm']==w['arm']=='pr':continue
     prefix='pr_pr' if u['arm']==w['arm'] else 'pr_partial'
     stats[prefix+'_matches']+=1
     stats[prefix+'_diffs']+=int(u['digests']!=w['digests'])
     if u['workers'][0]['partial'] or w['workers'][0]['partial']:stats[prefix+'_hit']+=1
   info['schedule_counts']=dict(stats)
   info['baseline_multidigest']=sum(len({tuple(x['digests']) for x in controls if x['tag']==j['tag'] and x['arm']=='pr'})>1 for j in specs)
  print(info)
  summary.append(info)
  rec=[]
  for j in specs:
   rr={(x['rep'],x['arm']):x for x in formal if x['tag']==j['tag']}
   for m,b in [('ordered','pr'),('partial','pr'),('partial','ordered')]:
    a1=[rr[i,m] for i in range(12)];b1=[rr[i,b] for i in range(12)]
    rec.append(dict(tag=j['tag'],arm=m,ref=b,arrival=j['arrival'],batch=j['batch'],
       saved=med([ratio(x['ms'],y['ms']) for x,y in zip(a1,b1)]),ttft=med([ratio(x['ttft'],y['ttft']) for x,y in zip(a1,b1)]),
       p95=round(ratio(q95([t for x in a1 for t in x['ttfts']]),q95([t for x in b1 for t in x['ttfts']])),4),
       different=sum(x['digests']!=y['digests'] for x,y in zip(a1,b1)),partial=sum(x['workers'][0]['partial'] for x in a1)))
  save(name+'_results.csv',rec)
  for m,b in [('partial','pr'),('partial','ordered')]:
   data=[x for x in rec if x['arm']==m and x['ref']==b]
   print(name,m,b,len(data),sum(x['saved']>0 for x in data),[med([x[k] for x in data]) for k in ('saved','ttft','p95')],ci([x['saved'] for x in data]),sum(x['different'] for x in data))
 if summary:P('quality.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':analyze()
