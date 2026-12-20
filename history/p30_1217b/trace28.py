import os,struct,mmap,hashlib,json,torch
from pathlib import Path as P
D=P(os.environ['PLE_PAGE']).parent
with (D/'control').open('rb') as f:page=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
def stamp():return struct.unpack_from('<Q',page,0)[0]
cache={}
last=0
position=0
def capture(logits,b):
    global position,last
    seq=stamp()
    if not seq&4:return
    rank=torch.distributed.get_rank()
    if seq!=last:
        position=0
        if seq&16:cache.clear()
        last=seq
    position+=1
    x=logits.detach().contiguous().cpu()
    def sig(a):return hashlib.sha256(a.view(torch.uint8).numpy()).hexdigest()
    if seq&16:cache[position]=x.clone()
    ref=cache.get(position)
    metrics={'seq':seq,'pos':position,'shape':list(x.shape),'same_shape':ref is not None and ref.shape==x.shape}
    if metrics['same_shape'] and x.numel():
        a=ref.float();v=x.float()
        valid=torch.isfinite(a)&torch.isfinite(v)
        err=(a-v)[valid].abs()
        metrics.update(bit_equal=sig(ref)==sig(x),maxerr=float(err.max()) if err.numel() else None,
                       invalid_changed=int(((~valid)&(a!=v)).sum()),nan=int(v.isnan().sum()),
                       top1_changed=int((a.argmax(-1)!=v.argmax(-1)).sum()))
        if valid.all():
            p=a.double().log_softmax(-1)
            metrics['mean_kl']=float((p.exp()*(p-v.double().log_softmax(-1))).sum(-1).mean())
    with (D/f'errors{rank}.jsonl').open('a') as f:f.write(json.dumps(metrics)+'\n')
    row=[seq,'logits',list(x.shape),sig(x),b.num_scheduled_tokens[:b.num_reqs].tolist()]
    with (D/f'steps{rank}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
def install_stable():
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops
    orig=ops._topk
    def top(logits,visible_blocks,token_topk,compress_ratio,block_indices,topk_workspace,topk_backend,prefill):
        k=token_topk//compress_ratio
        if not stamp()&8 or logits.shape[1]<=k:
            return orig(logits,visible_blocks,token_topk,compress_ratio,block_indices,topk_workspace,topk_backend,prefill)
        visible=visible_blocks.reshape(-1,1)
        # Bound the temporary sort storage for 128K. Stable ties use block ID.
        ix=torch.arange(logits.shape[1],device=logits.device)[None,:]
        for start in range(0,len(logits),256):
            sl=slice(start,start+256)
            vis=visible[sl] if visible.numel()>1 else visible
            chosen=torch.argsort(logits[sl].masked_fill(ix>=vis,-float('inf')),dim=1,descending=True,stable=True)[:,:k]
            block_indices[sl].copy_(chosen.masked_fill(chosen>=vis,-1))
        with (D/f'qsa{torch.distributed.get_rank()}').open('a') as f:f.write(str(stamp())+'\n')
    ops._topk=top
