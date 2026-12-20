import os,time,hashlib,sys
import torch, numpy as np
from pathlib import Path
N=Path('/opt/flashple/evaluations/qwen4_ple_p15_s1_20261215')
# Never let the APC sidecar shadow later plugins in the original resident.
if Path.cwd().resolve()==N.parent/'qwen4_local_s1_20261214_67' and str(N) in sys.path:sys.path.remove(str(N))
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
        data=np.memmap(p['buf'],mode='r',dtype=np.int16,offset=4096,shape=(height,2048))
        meta=np.memmap(p['buf'],mode='r+',dtype=np.int32,shape=(64,))
        keyarr=np.memmap(p['buf'],mode='r',dtype=np.int64,offset=4096+height*4096,shape=(height,16))
        st=worker.pq_state={}
        def stage(nt):
            i=st['pos']
            padded=nt
            nt=min(nt,int(meta[8])-i if p.get('apc',False) else st['step'])
            assert nt>0,(nt,padded,i,int(meta[8]))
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
                np.copyto(host[:nt].view(torch.int16).view(nt,2048).numpy(),data[off:off+nt])
                meta[5+rank]=min(int(wait*1000),2000000000)
                meta[1+rank]=i+nt
                if padded>nt:host[nt:padded].zero_()
                e._copy(device[:padded],host[:padded])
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
        st.update(step=p['step'],padding=0,pos=0,mode=p['mode'],verify=p['verify'],wait_ms=0,calls=0,ids_ok=True,hits=0,rows=0,dump=p.get('dump'))
        if p.get('q'):
            from eng_hook import patch
            worker.eng_undo=patch(st)
        torch.cuda.synchronize()
        return True
    if method=='after':
        if getattr(worker,'eng_undo',None):
            worker.eng_undo()
            worker.eng_undo=None
        torch.cuda.synchronize()
        st=worker.pq_state
        if 'shared' in st:st['shared']=int(st['shared'])
        return dict(st)
    if method=='restore':
        from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpPLEDiskOffloadEmbedding as Disk
        e,=[v for v in r.model.modules() if isinstance(v,Disk)]
        e.stage_rows=e.old_stage
        r.sampler=e.old_sampler
        return True
    raise ValueError(method)
