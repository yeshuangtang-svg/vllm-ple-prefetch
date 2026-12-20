import os,time,hashlib,sys
import torch, numpy as np
from pathlib import Path
N=Path('/opt/flashple/evaluations/qwen4_pq_s1_20261215')
if str(N) not in sys.path:sys.path.insert(0,str(N))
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
            install(worker,st)
        torch.cuda.synchronize()
        return True
    if method=='after':
        if getattr(worker,'pq_undo',None):
            src,src._topk,src._prefill_logits=worker.pq_undo
            worker.pq_undo=None
        torch.cuda.synchronize()
        return dict(worker.pq_state)
    raise ValueError(method)

def install(worker,st):
    import triton
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as src
    from deepops import radix,rank512
    from pqops import score_hist,finish_hist
    top,pre=src._topk,src._prefill_logits
    worker.pq_undo=(src,top,pre)
    mode=st['mode']
    if mode in ('stable','native'):return
    tmp={}
    def score(q,k,tab,starts,vis,ws,mq,w,query_offset,num_queries):
        nr=num_queries
        tmp.clear()
        if not (tab.shape[0]==1 and query_offset==0 and nr==q.shape[0] and 512<w<=4096 and q.dtype==k.dtype==torch.bfloat16 and q.stride(-1)==k.stride(-1)==tab.stride(-1)==vis.stride(0)==1):
            return pre(q,k,tab,starts,vis,ws,mq,w,query_offset=query_offset,num_queries=nr)
        hist=torch.empty((nr,256),device=q.device,dtype=torch.int32)
        tmp['hist']=hist
        score_hist[(nr,)](q,k,tab,vis,ws,hist,*q.stride()[:2],*k.stride()[:2],w,k.shape[1],q.shape[1],q.shape[-1],max(16,triton.next_power_of_2(q.shape[1])),int(mode[4:]),num_warps=4)
        return ws[:nr*w].view(nr,w)
    def select(x,vis,tok,ratio,ix,work):
        nr,w=x.shape
        hist=tmp.pop('hist',None)
        if not (512<w<=4096 and tok==2048 and ratio==4 and x.stride(1)==ix.stride(1)==vis.stride(0)==1):
            return top(x,vis,tok,ratio,ix,work)
        if mode.startswith('Q02') and hist is None:return top(x,vis,tok,ratio,ix,work)
        st['hits']+=1;st['rows']+=nr
        args=(vis,ix,ix,x.stride(0),ix.stride(0),triton.next_power_of_2(w),False)
        nw=8 if w>=1536 else 4
        if hist is None:radix[(nr,)](x,*args,num_warps=nw)
        else:finish_hist[(nr,)](x,hist,*args,num_warps=nw)
        if mode!='Q01':rank512[(nr,)](x,vis,ix,x.stride(0),ix.stride(0))
    if mode.startswith('Q02'):src._prefill_logits=score
    src._topk=select
