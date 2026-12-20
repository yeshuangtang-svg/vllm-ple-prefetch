import numpy as np,json,csv,collections as c
g=c.defaultdict(dict)
clean={}
M=['pr','p28','p31']
for d in ('long','short'):
 checks=[]
 for r in map(json.loads,open(d+'/io.jsonl')):
  if r['rep']>=0 and not r['tag'].startswith('smoke'):clean[d,r['tag'],r['rep']]=r['clean']
 for r in map(json.loads,open(d+'/timings.jsonl')):
  if r['tag'].startswith('smoke'):continue
  if r['rep']==-3:checks+=r['workers']
  if r['rep']>=0:g[d,r['tag'],r['rep']][r['arm']]=r
 print(d,'checks',sum(x['checks'] for x in checks),sum(x['calls'] for x in checks),'p31 checks',sum(x['checks'] for x in checks if x['mode']==2))
assert len(g)==540 and all(set(v)==set(M) for v in g.values())
rng=np.random.default_rng(31)
def fmt(v):return round(float(v),3)
def mixed(k):return all(g[k][m]['workers'][0]['mixed'] for m in M)

with open('aggregate.csv','w',newline='') as f:
 writer=csv.writer(f,lineterminator='\n')
 writer.writerow('scope candidate reference n ttft_gain_pct ttft_wins ci_low ci_high batch_gain_pct batch_wins ttft_request_p95_ms ref_ttft_request_p95_ms'.split())
 for d in ['all','long','short']:
  for ismix in [False,True]:
   ks=[k for k in g if (d=='all' or k[0]==d) and (not ismix or mixed(k))]
   for a,b in [('p31','pr'),('p31','p28'),('p28','pr')]:
    tt,ms=[np.array([100*(1-g[k][a][z]/g[k][b][z]) for k in ks]) for z in ['ttft','ms']]
    ci=np.percentile(np.median(rng.choice(tt,(10000,len(tt))),axis=1),[2.5,97.5])
    writer.writerow([d+('_mixed' if ismix else ''),a,b,len(ks),fmt(np.median(tt)),int(sum(tt>0)),*map(fmt,ci),fmt(np.median(ms)),int(sum(ms>0)),*[fmt(np.percentile([x for k in ks for x in g[k][m]['ttfts']],95)) for m in [a,b]]])
