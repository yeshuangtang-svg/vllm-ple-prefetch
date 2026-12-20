"""Cross-check P30 artifacts without importing torch. Run from the result directory."""
from pathlib import Path
import csv,statistics as st,json,collections,random,hashlib
F=Path('fixed')
def read(name):
 return [json.loads(t) for t in (F/name).read_text().splitlines()]
checks=read('checks.jsonl')
runs={z['seq']:z for z in read('runs.jsonl')}
assert len(runs)==244 and len(checks)==20 and (F/'complete').exists()
assert int((F/'rc').read_text())==0
modes='ABCD'
plan={x['tag']:x for x in json.loads(Path('plan.json').read_text())}
for t in ['long00','long01','long02','long04']:
 p=plan[t];rng=random.Random(p['seed'])
 batch=[[rng.randrange(200,20000) for i in range(p['length'])] for _ in range(p['batch'])]
 assert hashlib.sha256(json.dumps(batch,separators=(',',':')).encode()).hexdigest()==p['sha256']
count=0
for rank in range(2):
 traces=collections.defaultdict(list)
 for name in ['ids','steps']:
  for seq,*item in read(f'{name}{rank}.jsonl'):
   traces[seq,name].append(item)
 qsa=collections.Counter(map(int,(F/f'qsa{rank}').read_text().splitlines()))
 for c in checks:
  seq=c['seq']
  assert qsa[seq]>0
  if c['arm']==0:base=seq
  assert runs[base]['trace']==runs[seq]['trace'] and runs[base]['output']==runs[seq]['output']
  for name in ['ids','steps']:
   assert traces[base,name]==traces[seq,name] and traces[seq,name]
  w=runs[seq]['workers'][rank]
  assert w[1]==w[9]==sum(x[0]=='weight' for x in traces[seq,'ids'])
  count+=w[9]
print('verified rank step weight readbacks',count)
p=read('perf.jsonl')
assert len(p)==224
groups=collections.defaultdict(dict)
for o in p:
 assert o['arm']==modes[o['seq']%4]
 if o['rep']<0:continue
 w0,w1=o['workers']
 assert w0[:5]==w1[:5] and w0[6:]==w1[6:]
 assert w0[9]==0 and o['seq']&12==0
 assert (w0[7]>0)==(o['arm']=='D')
 assert o['trace']==runs[o['seq']]['trace']
 groups[o['tag'],o['rep']][o['arm']]=o
assert len(groups)==48
for (tag,rep),v in groups.items():
 assert ''.join(v)==['ABDC','BCAD','CDBA','DACB'][rep%4]
def tt(o):return st.median(o['ttft'])
out=[]
for tag in ['long00','long01','long04','long02']:
 for a,b in ['AB','AC','AD','BC','CD','BD']:
  sets=[groups[tag,i] for i in range(12)]
  x=[100*(1-tt(g[b])/tt(g[a])) for g in sets]
  r=random.Random(30)
  boot=sorted(st.median(r.choices(x,k=len(x))) for i in range(10000))
  out.append(dict(tag=tag,ref=a,arm=b,pct=st.median(x),lo=boot[249],hi=boot[9749],wins=sum(i>0 for i in x),count=len(x),paired_ms=st.median(tt(g[a])-tt(g[b]) for g in sets)))
with open('contrasts.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
print('PASS',len(out),'paired contrasts')
