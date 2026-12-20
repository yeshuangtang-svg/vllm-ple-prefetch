import json,hashlib,csv,sys
from pathlib import Path as P
def read(p):return json.loads(p.read_bytes())
def lines(p):return list(map(json.loads,p.read_bytes().splitlines()))
def audit(stage):
 root=P(stage+'_base')
 outputs=[]
 for arm in (('async','p28','buf','fault') if stage=='stable' else ('async','p28','repeat')):
  cand=P(stage+'_'+arm)
  for p in sorted(root.glob('long*.json')):
   key=p.stem
   if not (cand/p.name).exists():continue
   x,y=read(p),read(cand/p.name)
   forced=key.endswith('_forced')
   if forced:x=[dict(tokens=x)];y=[dict(tokens=y)]
   assert len(x)==len(y)
   ids=rows=devices=steps=consistent=logits=log_all=valid=valid_exact=nan=0
   for rank in ('0','1'):
    def pair(ext):
     a,b=(lines(d/(key+'.'+rank+'.'+ext+'.jsonl')) for d in (root,cand))
     if ext=='logits' and stage=='native':
      import numpy as np
      for d,meta in [(root,a),(cand,b)]:
       raw=np.fromfile(d/(key+'.'+rank+'.raw'),dtype='<f4').reshape(-1,248320)
       digests=[hashlib.sha256((x.view('<u4')>>16).astype('<u2').tobytes()).hexdigest() for x in raw]
       assert len(raw)>=len(meta) and [m['sha'] for m in meta]==digests[:len(meta)] and all(m['dtype']=='torch.bfloat16' for m in meta)
       if len(meta)!=len(raw):
        assert len(raw)==len(meta)+1
        print('Recomputed final BF16 hash from raw floats',d,key,rank,digests[-1])
        meta.append(dict(sha=digests[-1],nan=int(np.isnan(raw[-1]).sum())))
     assert len(a)==len(b),(ext,key,rank,len(a),len(b))
     return zip(a,b)
    for a,b in pair('rows'):
     steps+=1
     if a[:2]==b[:2]:ids+=1;rows+=int(a==b)
    if stage=='native':
     for a,b in pair('device'):devices+=int(a==b)
    for a,b in pair('logits'):
     log_all+=1;logits+=int(a['sha']==b['sha']);nan+=a['nan']+b['nan']
   out=dict(stage=stage,variant=arm,case=key,n=len(x),first=sum(a['tokens'][0]==b['tokens'][0] for a,b in zip(x,y)),exact=sum(a['tokens']==b['tokens'] for a,b in zip(x,y)),steps=steps,ids=ids,rows=rows,device=devices,logits=logits,log_steps=log_all,nan=nan)
   outputs.append(out)
  g=[r for r in outputs if r['variant']==arm]
  for filt in (False,True):
   h=[r for r in g if r['case'].endswith('_forced')==filt]
   if h: print(stage,arm,'forced' if filt else 'greedy',len(h),{k:sum(r[k] for r in h) for k in list(h[0])[3:]})
 if outputs:
  with open(stage+'-summary.csv','w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=outputs[0]);w.writeheader();w.writerows(outputs)
if __name__=='__main__':
 for stage in sys.argv[1:]:audit(stage)
