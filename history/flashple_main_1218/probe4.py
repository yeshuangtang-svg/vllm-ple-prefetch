"""Validation-only probes in separate copies. No PLE implementation switching."""
import os,hashlib,json,torch
from pathlib import Path
from trace28 import stamp,install_stable
root=Path(os.environ['PLE_PAGE']).parent
def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()
def log(kind,**kw):
    path=root/f'{kind}{torch.distributed.get_rank()}.jsonl'
    with path.open('a') as f:
        print(json.dumps(dict(seq=stamp(),**kw)),file=f)
def attach(cls):
    orig=cls.__init__
    def create(e,*args,**kw):
        orig(e,*args,**kw)
        if e._dummy:return
        assert set(e._planes)=={'weight'}
        assert e._planes['weight'][1].dtype==torch.bfloat16
        install_stable()
        gather=e._gather_host_rows
        extra=0
        forecast=getattr(e,'forecast',None)
        if forecast:
            import vllm.models.qwen4_exp.nvidia.flashple as impl
            copy=impl._copy
            def measure(table,ticket,src,dst,size):
                nonlocal extra
                extra+=size
                return copy(table,ticket,src,dst,size)
            impl._copy=measure
        def checked(ids):
            nonlocal extra
            extra=0
            look=bool(forecast and forecast.pending is not None)
            gather(ids)
            if not stamp()&4:return
            n=e.audit_n
            assert 0<n<=len(ids)
            pad=digest(ids[n:])
            ids=ids[:n]
            keys,inv=ids.flatten().unique(return_inverse=True)
            sh=keys//e._shard_size
            loc=keys-sh*e._shard_size
            buf=torch.empty((len(keys),256),dtype=torch.uint8,device='cpu')
            e._read_rows('weight',sh,loc,buf)
            actual=e._planes['weight'][1][:len(ids)].view(torch.uint8).reshape(-1,256)
            ok=torch.equal(actual,buf[inv])
            log('rows',ids=digest(ids),weight=digest(actual),ok=ok,n=len(ids),
                extra=extra,pad=pad,look=look,direct=bool(getattr(e,'_direct_fds',False)))
            if not ok:raise RuntimeError('row readback mismatch')
        e._gather_host_rows=checked
    cls.__init__=create
def capture(logits,b):
    if not stamp()&4:return
    x=logits.detach().contiguous().cpu()
    log('logits',shape=list(x.shape),dtype=str(x.dtype),sha=digest(x),
        nan=int(x.isnan().sum()),inf=int(x.isinf().sum()),
        top=x.argmax(-1).tolist() if x.numel() else [],
        scheduled=b.num_scheduled_tokens[:b.num_reqs].tolist())
