import os,sys,struct,json,tempfile,random,errno
from pathlib import Path
sys.path.insert(0,str(Path('main/vllm/models/qwen4_exp/nvidia').resolve()))
from flashple_direct import direct_read
import torch
torch.set_num_threads(1)
rng=random.Random(303)
def run(paths,bases,sizes,width,repeat=1):
 fds=torch.tensor([os.open(p,os.O_RDONLY|os.O_DIRECT) for p in paths])
 ref=[os.open(p,os.O_RDONLY) for p in paths]
 try:
  for _ in range(repeat):
   vals=[]
   for i,n in enumerate(sizes):
    vals.extend((i,j) for j in sorted([0,0,n-1]+rng.choices(range(n),k=min(320,n))))
   s,x=map(torch.tensor,zip(*vals))
   rows=torch.empty((len(x),width),dtype=torch.uint8)
   direct_read(fds,torch.tensor(bases),s,x,rows)
   expected=b''.join(os.pread(ref[i],width,bases[i]+j*width) for i,j in vals)
   assert rows.numpy().tobytes()==expected
  print('BYTE_EXACT',len(paths),len(vals),width,repeat)
  try:direct_read(fds,torch.tensor(bases),torch.tensor([0]),torch.tensor([paths[0].stat().st_size//width+2]),rows[:1])
  except ValueError as e:assert "truncated at offset" in str(e)
  else:raise AssertionError('missing short-read error')
  direct_read(fds,torch.tensor(bases),s,x,rows)
  assert rows.numpy().tobytes()==expected
  try:direct_read(fds,torch.tensor(bases),torch.tensor([len(paths)]),x[:1],rows[:1])
  except OSError as e:assert e.errno==errno.EINVAL
  else:raise AssertionError('missing bounds error')
 finally:
  for f in fds.tolist()+ref:os.close(f)
with tempfile.TemporaryDirectory(dir='.') as d:
 a=Path(d)/'a';b=Path(d)/'b'
 for w in (1,16,256,511,4096):
  a.write_bytes(rng.randbytes(4067+137*w));b.write_bytes(rng.randbytes(4094+312*w))
  run([a,b],[4067,4094],[137,312],w,3)
root=Path('../../model-view')
idx=json.loads((root/'model.safetensors.index.json').read_bytes())['weight_map']
paths=[];bases=[];sizes=[]
for f in sorted({v for k,v in idx.items() if 'ngram_embedding.shard_' in k}):
 p=root/f
 with p.open('rb') as h:
  n=struct.unpack('<Q',h.read(8))[0];meta=json.loads(h.read(n))
  k=next(k for k in meta if 'ngram_embedding.shard_' in k)
  a=meta[k]
  assert a['dtype']=='BF16' and a['shape'][1]==128
  paths.append(p);bases.append(n+8+a['data_offsets'][0]);sizes.append(a['shape'][0])
assert len(paths)==11
run(paths,bases,sizes,256,2)
print('PASS EOF/bounds/recovery and real BF16 shards')
