"""Check complete ordered hash streams, independent of asynchronous file labels."""
from pathlib import Path as P
import numpy as np,json,hashlib,re,sys
def read(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
results={}
for arm in ['base','p28','async','buf']:
 root=P('real_'+arm)
 for rank in (0,1):
  r=[]
  meta=[]
  for f in sorted(root.glob('doc*.'+str(rank)+'.logits.jsonl')):
   for x in read(f):meta.append((f.stem.split('.')[0],x['sha'],x['n']))
  for file in sorted(root.glob('doc*.'+str(rank)+'.raw')):
   raw=np.fromfile(file,dtype='<f4').reshape(-1,248320)
   for x in raw:
    assert np.isfinite(x).all()
    r.append((file.stem.split('.')[0],hashlib.sha256((x.view('<u4')>>16).astype('<u2').tobytes()).hexdigest()))
  if arm=='base':
   ref=[(i,h) for i,h in r]
  else:
   ref=results['real_base_'+str(rank)]['raw']
  assert len(r)==60 and [x[1] for x in r]==[x[1] for x in ref]==[x[1] for x in meta]
  results[str(root)+'_'+str(rank)]=dict(raw=r,label_differences=[[i,k,v[0]] for i,((k,h),v) in enumerate(zip(r,meta)) if k!=v[0]])
  print(arm,rank,len(r),results[str(root)+'_'+str(rank)]['label_differences'])
for arm in ['async','p28','repeat']:
 total=same=0
 for p in sorted(P('native_base').glob('*forced*.topk.jsonl')):
  a,b=read(p),read(P('native_'+arm)/p.name)
  assert len(a)==len(b)
  total+=len(a);same+=sum(x==y for x,y in zip(a,b))
 print('TopK sequence hashes',arm,same,total)
 results['native_'+arm]=dict(same=same,total=total)
P('rawcheck.json').write_text(json.dumps(results,indent=1))
