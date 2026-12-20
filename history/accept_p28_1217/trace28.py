import os,struct,mmap,hashlib,json,torch
from pathlib import Path as P
D=P(os.environ['PLE_PAGE']).parent
with (D/'control').open('rb') as f:page=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
def stamp():return struct.unpack_from('<Q',page,0)[0]
def capture(logits,b):
    seq=stamp()
    if not seq&4:return
    rank=torch.distributed.get_rank()
    x=logits.detach().contiguous().view(torch.uint8).cpu().numpy()
    row=[seq,'logits',list(logits.shape),hashlib.sha256(x).hexdigest(),b.num_scheduled_tokens[:b.num_reqs].tolist()]
    with (D/f'steps{rank}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
def install_stable():
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops
    orig=ops._topk
    def top(logits,visible_blocks,token_topk,compress_ratio,block_indices,topk_workspace,topk_backend,prefill):
        k=token_topk//compress_ratio
        if not stamp()&8 or logits.shape[1]<=k:
            return orig(logits,visible_blocks,token_topk,compress_ratio,block_indices,topk_workspace,topk_backend,prefill)
        visible=visible_blocks.reshape(-1,1)
        mask=torch.arange(logits.shape[1],device=logits.device)[None,:]>=visible
        chosen=torch.argsort(logits.masked_fill(mask,-float('inf')),dim=1,descending=True,stable=True)[:,:k]
        block_indices.copy_(chosen.masked_fill(chosen>=visible,-1))
        with (D/f'qsa{torch.distributed.get_rank()}').open('a') as f:f.write(str(stamp())+'\n')
    ops._topk=top
