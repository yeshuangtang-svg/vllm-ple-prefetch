from pathlib import Path as P
from math import exp
import json,csv
def read(p):return list(map(json.loads,p.read_bytes().splitlines()))
scores=[]
for arm in ['base','async','p28','buf']:
 d=P('real_'+arm)
 rows=read(d/'scores.jsonl')
 if arm=='base':ref=rows
 n=sum(r['n'] for r in rows)
 nll=sum(r['sum_nll'] for r in rows)/n
 print(arm,len(rows),n,nll,exp(nll),sum(x['generated']==y['generated'] for x,y in zip(ref,rows)),sum(x['digest']==y['digest'] for x,y in zip(ref,rows)))
 for x,y in zip(ref,rows):
  assert x['sha']==y['sha']
  scores.append(dict(mode=arm,**y))
 for ext in ('rows','device','logits'):
  v=[]
  for r in rows:
   for rank in range(2):
    fn=r['case']+'.'+str(rank)+'.'+ext+'.jsonl'
    a,b=[read(p/fn) for p in (P('real_base'),d)]
    v.extend([i==j for i,j in zip(a,b)]+[False]*abs(len(a)-len(b)))
  print(ext,sum(v),len(v))
with open('quality.csv','w',newline='') as out:
 w=csv.DictWriter(out,fieldnames=list(scores[0]));w.writeheader();w.writerows(scores)

