import os,hashlib,json,torch
from pathlib import Path
D=Path(os.environ['AUDIT_ROOT'])
def case():
 p=D/'case'
 return p.read_text().strip() if p.exists() else ''
def rank():return torch.distributed.get_rank()
def record(k,obj):
 tag=case()
 if not tag:return
 with (D/f'{tag}.{rank()}.{k}.jsonl').open('a') as f:print(json.dumps(obj),file=f)
def digest(t):return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
def logits7(logits,b):
 if not case():return
 x=logits.detach().contiguous().cpu()
 file=D/f'{case()}.{rank()}.raw'
 with file.open('ab') as f:
  at=f.tell()
  f.write(x.float().numpy().tobytes())
 record('logits',dict(sha=digest(x),shape=list(x.shape),dtype=str(x.dtype),at=at,n=b.num_scheduled_tokens[:b.num_reqs].tolist(),nan=int(x.isnan().sum())))
 if case().endswith('_forced'):
  # Diagnostic copies only. Save unmodified logits first and force identical
  # continuation histories after the last prefill step on both TP ranks.
  tag=case().split('_')[0]
  ref=json.loads((D.parent/'forced_tokens.json').read_text())[tag]
  step=len((D/f'{case()}.{rank()}.logits.jsonl').read_text().splitlines())
  i=step-{'long01':4,'long02':16}[tag]
  if 0<=i<len(ref):
   logits.fill_(-float('inf'))
   logits[...,ref[i]]=0
def attach(e):
 from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops
 if getattr(ops,'audited7',False):return
 ops.audited7=True
 orig=ops._topk
 stable=os.environ['STABLE7']=='1'
 def top(logits,visible_blocks,token_topk,compress_ratio,block_indices,topk_workspace,topk_backend,prefill):
  k=token_topk//compress_ratio
  if not stable or logits.shape[1]<=k:
   value=orig(logits,visible_blocks,token_topk,compress_ratio,block_indices,topk_workspace,topk_backend,prefill)
   if case().endswith('_forced') and not torch.cuda.is_current_stream_capturing():
    record('topk',[list(block_indices.shape),digest(block_indices)])
   return value
  vis=visible_blocks.reshape(-1,1)
  ids=torch.arange(logits.shape[1],device=logits.device)[None,:]
  for start in range(0,len(logits),256):
   sl=slice(start,start+256)
   v=vis[sl] if vis.numel()>1 else vis
   chosen=torch.argsort(logits[sl].masked_fill(ids>=v,-float('inf')),dim=1,descending=True,stable=True)[:,:k]
   block_indices[sl].copy_(chosen.masked_fill(chosen>=v,-1))
  record('stable',[int(logits.shape[1]),int(len(logits))])
 ops._topk=top
 gather=e._gather_host_rows
 def audit(ids):
  gather(ids)
  if case():
   record('rows',[len(ids),digest(ids),{k:digest(host[:len(ids)]) for k,(_,host) in e._planes.items()}])
 e._gather_host_rows=audit
 if getattr(e,'prefetch',None) is not None:
  from vllm.models.qwen4_exp.nvidia import ple_prefetch as pf
  gaps=pf._gaps
  def observe(*a,**kw):
   result=gaps(*a,**kw)
   record('hits',[len(a[1]),sum(b-a for a,b in result)])
   return result
  pf._gaps=observe
 if hasattr(e,'_direct_sources'):
  import vllm.fs_io_C as fd
  import errno
  direct=fd.read_ple_rows
  def audited(*a,**kw):
   if case():
    record('direct',[len(a[-1])])
    if os.environ['FAULT7']=='1':
     record('injected',['EIO'])
     a[-1].fill(0)
     raise OSError(errno.EIO,'simulated direct failure')
   return direct(*a,**kw)
  fd.read_ple_rows=audited

