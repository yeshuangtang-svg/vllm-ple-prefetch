import os,struct,mmap,torch
from functools import lru_cache
with open(os.environ["LAB_PAGE"],"r+b") as f:page=mmap.mmap(f.fileno(),0)
@lru_cache(maxsize=1)
def rank():return torch.distributed.get_rank()
def note(b):
    mode,seq=struct.unpack_from('<QQ',page,0)
    offset=4096*(1+rank())
    prev,a,c,n,last=struct.unpack_from('<5Q',page,offset)
    if prev!=seq:a=c=n=0
    if a:assert last==mode
    mixed=bool(b.has_prefill and not b.is_prefilling_np[:b.num_reqs].all())
    struct.pack_into('<5Q',page,offset,seq,a+1,c+mixed,n+int(b.num_scheduled_tokens[:b.num_reqs].sum()),mode)
    return mode
