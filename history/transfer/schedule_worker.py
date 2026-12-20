import os,time,hashlib,sys
import torch, numpy as np
from pathlib import Path
import ctypes as C
N=Path('/opt/flashple/evaluations/qwen4_flashple_2126_s1_20261216')
def ptr(x):return C.c_void_p(x.ctypes.data)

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
        lib=C.CDLL(str(N/'publish.so'))
        mask=p['size']-1
        slots=np.memmap(p['buf'],mode='r',dtype='i',offset=4096+height*4224,shape=(mask+1,))
        ix=np.empty(4096*16,dtype='i')
        st=worker.pq_state={}
        def stage(nt):
            n=min(nt,int(meta[8]))
            st['pos']+=n;st['calls']+=1
            if st['mode']=='native' or not meta[9]:
                st['native']+=1
                return e.old_stage(nt)
            a=e._host_ids[:n].view(n,16).numpy()
            assert a.flags.c_contiguous and a.dtype==np.int64 and 0<n<=4096
            dev,host=e._planes['weight']
            buf=host[:n].view(torch.int16).view(n,2048).numpy()
            needed=lib.locate(ptr(a),n*16,ptr(slots),mask,ptr(keyarr),ptr(ix))
            missing=np.flatnonzero((ix[:n*16].reshape(n,16)<0).any(axis=1))
            if missing.size:
                # Entire unseen tokens use the deployed shard reader, including decode rows in mixed steps.
                e._gather_host_rows(e._host_ids[:n].index_select(0,torch.from_numpy(missing)))
                buf[missing]=buf[:len(missing)].copy()
            start=time.monotonic()
            while True:
                ready=lib.available(ptr(meta))
                if ready>=needed:break
                if ready<0 or time.monotonic()-start>45:
                    st['fallback']+=1
                    return e.old_stage(nt)
                time.sleep(.00005)
            st['wait_ms']+=(time.monotonic()-start)*1000
            lib.unpack(ptr(ix),n*16,ptr(data),ptr(buf))
            st['hits']+=n-int(missing.size);st['miss']+=int(missing.size)
            if st['verify']:
                # Full reference only in validation. Replay the computed data after comparing.
                actual=buf.copy()
                e._gather_host_rows(e._host_ids[:n])
                st['ids_ok']=st['ids_ok'] and bool(np.array_equal(actual,buf))
                buf[:]=actual
            if nt>n:host[n:nt].zero_()
            e._copy(dev[:nt],host[:nt])
        e.stage_rows=stage
        class Sampler:
            def __getattr__(self,key):return getattr(e.old_sampler,key)
            def __call__(self,*a,**kw):
                if st['verify'] and a and torch.is_tensor(a[0]):
                    x=a[0].detach().contiguous()
                    st['hashes'].append(hashlib.sha256(x.view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
                return e.old_sampler(*a,**kw)
        r.sampler=Sampler()
        return rank
    if method=='before':
        worker.pq_state.clear()
        worker.pq_state.update(pos=0,mode=p['mode'],verify=p['verify'],wait_ms=0,calls=0,ids_ok=True,hits=0,miss=0,native=0,fallback=0,hashes=[])
        torch.cuda.synchronize()
        return True
    if method=='after':
        torch.cuda.synchronize()
        return dict(worker.pq_state)
    if method=='restore':
        from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpPLEDiskOffloadEmbedding as Disk
        e,=[v for v in r.model.modules() if isinstance(v,Disk)]
        e.stage_rows=e.old_stage;r.sampler=e.old_sampler
        return True
    raise ValueError(method)
