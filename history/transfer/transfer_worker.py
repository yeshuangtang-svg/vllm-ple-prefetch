import os,time,hashlib,sys
import torch, numpy as np
from pathlib import Path
N=Path('/opt/flashple/evaluations/qwen4_pq_s1_20261215')

def apply(worker,method,p):
    r=worker.model_runner
    if method=='setup':
        from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpPLEDiskOffloadEmbedding as Disk
        e,=[v for v in r.model.modules() if isinstance(v,Disk)]
        if not hasattr(e,'old_stage'):
            e.old_stage=e.stage_rows;e.old_sampler=r.sampler
        rank=torch.distributed.get_rank()
        assert rank in (0,1)
        height=p['capacity']
        data=np.memmap(p['buf'],mode='r+',dtype=np.int16,offset=4096,shape=(height,2048))
        meta=np.memmap(p['buf'],mode='r+',dtype=np.int32,shape=(64,))
        keyarr=np.memmap(p['buf'],mode='r',dtype=np.int64,offset=4096+height*4096,shape=(height,16))
        from vllm.distributed import get_tp_group
        import torch.distributed as dist
        grp=get_tp_group().device_group
        dev0,host0=e._planes['weight']
        reg=torch.cuda.cudart().cudaHostRegister(data.ctypes.data,data.nbytes,0)
        direct=torch.from_numpy(data).view(torch.bfloat16).view(height,16,128)
        worker.bufreg=data
        worker.reg_ok=int(reg)==0
        worker.xferinfo=dict(reg=int(reg),pinned=direct.is_pinned(),host_pinned=host0.is_pinned(),backend=str(dist.get_backend(grp)),p2p=torch.cuda.can_device_access_peer(rank,1-rank))
        tmp=torch.empty_like(dev0[:2048])
        st=worker.pq_state={}
        def stage(nt):
            i=st['pos']
            padded=nt
            nt=min(nt,st['step'])
            st['padding']+=padded-nt
            if st['mode']=='native':
                e.old_stage(padded)
            else:
                start=time.monotonic()
                while meta[0]<i+nt:
                    if meta[0]<0 or time.monotonic()-start>70:raise RuntimeError(('reader timeout',i,nt,int(meta[0])))
                    time.sleep(.00008)
                wait=(time.monotonic()-start)*1000
                st['wait_ms']+=wait
                off=i%height
                if st['verify']:
                    a=e._host_ids[:nt].view(nt,-1).numpy()
                    st['ids_ok']=st['ids_ok'] and np.array_equal(a,keyarr[off:off+nt])
                device,host=e._planes['weight']
                src=direct[off:off+nt].reshape_as(host[:nt])
                dst=device[:nt]
                mode=st['mode']
                if mode=='copy':
                    host[:nt].copy_(src)
                    e._copy(dst,host[:nt]);st['h2d']+=nt*4096
                elif mode=='pin':
                    e._copy(dst,src);st['h2d']+=nt*4096
                elif mode=='bcast':
                    if rank==0:
                        e._copy(dst,src);st['h2d']+=nt*4096
                    dist.broadcast(dst,src=0,group=grp)
                    st['collectives']+=1
                elif mode=='shard':
                    half=nt//2
                    e._copy(tmp[:half],src[rank*half:(rank+1)*half]);st['h2d']+=half*4096
                    dist.all_gather_into_tensor(dst,tmp[:half],group=grp)
                    st['collectives']+=1
                if padded>nt:device[nt:padded].zero_()
                if st['verify']:
                    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
                    with gpu_sync_allowed():
                        st['ids_ok']=bool(st['ids_ok'] and torch.equal(dst.cpu().view(torch.int16),src.view(torch.int16)))
                meta[1+rank]=i+nt
            st['pos']+=nt;st['calls']+=1
        e.stage_rows=stage
        class Sampler:
            def __getattr__(self,key):return getattr(e.old_sampler,key)
            def __call__(self,*a,**kw):
                if st.get('verify') and a and torch.is_tensor(a[0]):
                    x=a[0].detach().contiguous()
                    st['hash']=hashlib.sha256(x.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                    if st.get('dump') and rank==0:
                        np.save(N/(st['dump']+'.npy'),x.float().cpu().numpy())
                return e.old_sampler(*a,**kw)
        r.sampler=Sampler()
        return rank
    if method=='before':
        st=worker.pq_state
        st.clear()
        st.update(h2d=0,collectives=0,info=worker.xferinfo,step=p['step'],padding=0,pos=0,mode=p['mode'],verify=p['verify'],wait_ms=0,calls=0,ids_ok=True,hits=0,rows=0,dump=p.get('dump'))
        if p.get('q'):
            install(worker,st)
        torch.cuda.synchronize()
        return True
    if method=='after':
        if getattr(worker,'pq_undo',None):
            src,src._topk,src._prefill_logits=worker.pq_undo
            worker.pq_undo=None
        torch.cuda.synchronize()
        return dict(worker.pq_state)
    if method=='restore':
        from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpPLEDiskOffloadEmbedding as Disk
        e,=[v for v in r.model.modules() if isinstance(v,Disk)]
        torch.cuda.synchronize()
        e.stage_rows=e.old_stage;r.sampler=e.old_sampler
        if getattr(worker,'reg_ok',False):
            rc=torch.cuda.cudart().cudaHostUnregister(worker.bufreg.ctypes.data)
            assert int(rc)==0,rc
        worker.reg_ok=False;worker.bufreg=None
        return True
    if method=='probe':return worker.xferinfo
    raise ValueError(method)
