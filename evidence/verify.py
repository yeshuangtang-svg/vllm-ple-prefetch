"""Offline TTFT / accuracy / CPU-profile checks. Python 3.11+ (no GPU)."""
import json, hashlib, csv, statistics, math, random, sys
from pathlib import Path
from collections import defaultdict
P=Path
root=P(__file__).resolve().parent
def lines(p):
 return [json.loads(x) for x in p.read_bytes().splitlines()]
def read_csv(p):
 with open(p,newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def write_csv(p,rows):
 with open(p,'w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def med(values):
 return statistics.median(values)
def analyze(d,write=False):
 full=defaultdict(dict); seq=[];cold=[]; stats=[];raw=[]
 spec=json.loads((d/'inputs.json').read_bytes())
 for i,n in enumerate([8192,32768,131072]):
  gen=random.Random(34321+i)
  ids=[gen.randrange(200,20000) for _ in range(n)]
  assert hashlib.sha256(json.dumps([ids],separators=(',',':')).encode()).hexdigest()==spec[str(n)]
 for f in sorted((d/'runs').glob('*.jsonl')):
  for r in lines(f):
   assert r['sha']==spec[str(r['n'])] and len(r['ids'])==8 and r['ms']>0
   if 'pair' in r:
    mode=r['mode']
    seq.append((r['start'],r['end'],r['label']))
    if r['cache']=='cold':cold.append(r['pages'][0])
    key=(mode+'_'+r['cache']) if r['pages'] else mode
    pair=r['pair']
   else:
    mode,b=f.stem.split('-');pair='block'+b;key=mode+'_ab'
   if r['rep']<0:continue
   group=full[(r['n'],pair,r['rep'])]
   assert key not in group
   group[key]=r
   raw.append(dict(n=r['n'],pair=pair,rep=r['rep'],run=f.stem,arm=key,ttft_ms=r['ms'],tokens=json.dumps(r['ids']),read_bytes=r.get('io','')))
 seq.sort()
 assert all(x[1]<=y[0] for x,y in zip(seq,seq[1:]))
 assert len(raw)==420 and len(seq)==540,(len(raw),len(seq))
 assert all(r['pages'][0]==0 for f in (d/'runs').glob('buf*.jsonl') for r in lines(f) if r['cache']=='cold'),"see mincore counts"
 print('timed requests',len(raw),'all rotated samples incl warmups',len(seq),'max pages left',max(cold))
 pairs=[]
 for a,b,count in [('async_ab','packed_ab',10),('bare_cold','packed',12),('bare_warm','packed',12),('pr','packed',12),('buffered_cold','packed',12),('buffered_warm','packed',12)]+[(a+'_'+c,'buffered_'+c,12) for c in ('cold','warm') for a in ('basync','bare')]+[('bare_'+c,'basync_'+c,12) for c in ('cold','warm')]:
  for n in [8192,32768,131072]:
   s=[]
   for (nn,p,r),v in sorted(full.items()):
    if nn!=n or not {a,b}<=v.keys():continue
    x,y=v[a],v[b]
    g=(1-y['ms']/x['ms'])*100
    h=dict(n=n,reference=a,candidate=b,pair=p,rep=r,ref_ms=x['ms'],new_ms=y['ms'],pct=g,first=int(x['ids'][0]==y['ids'][0]),all8=int(x['ids']==y['ids']))
    pairs.append(h);s.append(h)
   assert len(s)==count,(a,b,n,len(s),count)
   g=[r['pct'] for r in s]
   stats.append(dict(n=n,ref=a,new=b,ref_ms=med([r['ref_ms'] for r in s]),new_ms=med([r['new_ms'] for r in s]),pct=med(g),lo=min(g),hi=max(g),wins=sum(v>0 for v in g),pairs=len(g),first=sum(r['first'] for r in s),all8=sum(r['all8'] for r in s)))
 if write:
  for fname,rows in [('summary.csv',stats),('pairs.csv',pairs),('requests.csv',raw)]:write_csv(d/fname,rows)
 else:assert [dict((k,str(v)) for k,v in row.items()) for row in stats]==read_csv(d/'summary.csv')
 for x in stats:print('{ref:12} {new:13} {n:6} {ref_ms:8.1f} -> {new_ms:8.1f} {pct:6.2f}% [{lo:.1f},{hi:.1f}] {wins}/{pairs}, first {first}, all {all8}'.format(**x))
 return stats
def quality(d):
 raw=json.loads((d/'rawcheck.json').read_text())
 for name in ['real_buf','real_p28','real_async']:
  for rank in ('0','1'):
   expected=raw['real_base_'+rank]['raw']
   observed=raw[name+'_'+rank]['raw']
   assert len(observed)==60 and observed==expected,(name,rank)
 print('120/120 raw rank-step hashes verified for each quality candidate')
 scores=read_csv(d/'quality.csv')
 ref=[r for r in scores if r['mode']=='base']
 assert len(ref)==18
 for arm in ('base','async','p28','buf'):
  rows=[r for r in scores if r['mode']==arm]
  assert len(rows)==18
  n=sum(int(r['n']) for r in rows)
  nll=math.fsum(float(x['sum_nll']) for x in rows)/n
  assert n==76782
  print(arm,'NLL, PPL, equal NLL digests and outputs',nll,math.exp(nll),sum(a['sha']==b['sha'] and a['digest']==b['digest'] for a,b in zip(rows,ref)),sum(a['generated']==b['generated'] for a,b in zip(rows,ref)))
 for stage in ('native','stable'):
  groups=defaultdict(list)
  for row in read_csv(d/(stage+'-summary.csv')):groups[row['variant'],row['case'].endswith('forced')].append(row)
  for k,rows in groups.items():
   print(stage,k,{f:sum(int(x[f]) for x in rows) for f in ('n','first','exact','steps','ids','rows','device','logits','log_steps','nan')})
if __name__=='__main__':
 analyze(root)
 quality(root)
 if (root/'SHA256SUMS').is_file():
  for line in (root/'SHA256SUMS').read_text().splitlines():
   expected,path=line.split('  ',1)
   assert hashlib.sha256((root/path).read_bytes()).hexdigest()==expected,path
 print('Verified')