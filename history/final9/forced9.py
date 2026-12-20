import json,itertools
from pathlib import Path as P
def read(x):return json.loads(P(x).read_text())
def lines(x):return [json.loads(t) for t in x.read_text().splitlines()] if x.exists() else []
def first(x,y):
 return next((i for i,(a,b) in enumerate(itertools.zip_longest(x,y),1) if a!=b),None)
summary=[]
for tag,ref in read('forced_tokens.json').items():
 k=tag+'_forced'
 for rank in (0,1):
  dirs=[P(f'{a}_native') for a in ['base','p28']]
  ok=[(d/(k+'.json')).exists() and read(d/(k+'.json'))==ref for d in dirs]
  r=dict(tag=tag,rank=rank,same_history=all(ok))
  for field in ('rows','logits','topk','direct','hits'):
   x,y=[lines(d/f'{k}.{rank}.{field}.jsonl') for d in dirs]
   r[field]=dict(n=[len(x),len(y)],first_diff=first(x,y),equal=bool(x) and x==y)
   if field=='rows':
    r['first_id_difference']=first([t[:2] for t in x],[t[:2] for t in y])
   if field=='logits':r['nan']=any(t['nan'] for t in x+y)
  summary.append(r)
  print(r,flush=True)
P('forced.json').write_text(json.dumps(summary,indent=2))
assert len(summary)==4
for r in summary:
 assert r['same_history'] and r['rows']['equal'] and min(r['logits']['n'])>=8 and not r['nan'] and r['direct']['n'][1]>0,r
assert all(r['logits']['equal'] for r in summary),'native QSA paired logits differ at fixed history; see forced.json'
