"""Exercise P31 using real P28 copy semantics, without loading model weights."""
import ast, torch, os, random
from pathlib import Path
from types import SimpleNamespace as Box
from spans31 import gather,mark
import numpy as np
src=Path(os.environ['U'])/'native_3233/impl/vllm/models/qwen4_exp/nvidia/ngram_embedding.py'
tree=ast.parse(src.read_text())
fn=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=='_copy_predicted_rows')
exec('from __future__ import annotations\n'+ast.unparse(fn))
torch.manual_seed(31)
table=torch.randint(256,(200,256),dtype=torch.uint8)
def distinct(x):
    k,inv=x.unique(return_inverse=True)
    return k,inv,k*0,k
def read(name,sh,loc,out):
    out.copy_(table[loc])
def fixture(layout):
    return Box(num_reqs=len(layout),is_prefilling_np=np.array([i>=0 for i,_,_ in layout]),
        idx_mapping_np=[i for i,_,_ in layout],num_computed_prefill_tokens_np=[off for _,off,_ in layout],
        num_scheduled_tokens=[size for _,_,size in layout],prefill_len_np=[100]*len(layout))
rng=random.Random(31)
extra=rej=0
for i in range(160):
    host=torch.zeros(64,16,128,dtype=torch.bfloat16)
    ids=torch.randint(200,(12,16))
    keys=ids.unique()
    pred=Box(ids=ids,distinct=keys,packed={'weight':table[ids]})
    e=Box(_fds=True,_overlap=True,_planes={'weight':(None,host)},_distinct_rows={'weight':torch.empty_like(table)},
          _next_rows={'weight':table[keys]},_distinct_ids=distinct,_read_rows=read,
          _take_next_read=lambda:pred if i%11 else None)
    e._copy_predicted_rows=lambda x,p:_copy_predicted_rows(e,x,p)
    s=e._s31=Box(e=e,extra=0,hits=0,reject=0,segments=0,current=lambda:10)
    mark([(None,e)],fixture([(k,0,4) for k in range(3)]))
    pieces=[]
    for key in rng.sample(range(3),rng.randint(1,3)):
        shift=rng.randint(0,2)
        length=rng.randint(1,4-shift)
        pieces+= [(-1,0,1,torch.randint(200,(1,16))),(key,4+shift,length,ids[4*key+shift:4*key+shift+length].clone())]
    if i%4==0:pieces[-1][3][0,0]=(pieces[-1][3][0,0]+1)%200
    if i%5==0:pieces.append((-1,0,1,torch.randint(200,(1,16))))
    mark([(None,e)],fixture([p[:3] for p in pieces]))
    x=torch.cat([p[-1] for p in pieces])
    if i%13==0:x=ids
    if i%17==0:x=torch.cat([x[:1],ids])
    if i%19==0:x=ids[:8]
    gather(e,x,s)
    assert torch.equal(host[:len(x)].view(torch.uint8),table[x]),i
    extra+=s.extra
    rej+=s.reject
assert extra and rej
print('SELFTEST OK',160,extra,rej,flush=True)
