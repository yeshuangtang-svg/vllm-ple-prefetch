from lab2729.orig_compare_worker import call as original,Window
import torch, hashlib

def call(worker,action,p):
    if action=='install':return original(worker,'install',None)
    r=worker.model_runner
    st=worker.p25_state
    e=st['e']
    if action=='begin':
        original(worker,'begin',dict(mode='pr',chunk=p['chunk'],check=False))
        st.update(single=None,params=p,samples=[],verify=p.get('check'),next=0,hashes=[],policy='pr',shadow=0)
        if p['mode'] in ('bg','ordered','partial'):
            from lab2729.single import OneStep
            s=OneStep(st,p['mode'])
            st['single']=s
            st['policy']=p['mode']
            e.start_next_read=s.start
            e._gather_host_rows=s.gather
        if p['mode'] in ('ahead','stripe'):activate(st,r,p['mode'])
        if st['verify']:
            start=e.start_next_read
            def count(n):
                st['next']+=1
                return start(n)
            e.start_next_read=count
            record(st)
        st['qsa_calls']=0
        if p.get('stable'):
            from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops
            assert 'orig_qsa' not in st
            old=st['orig_qsa']=ops._topk
            def stable(logits,visible_blocks,token_topk,compress_ratio,block_indices,topk_workspace,topk_backend,prefill):
                k=token_topk//compress_ratio
                if logits.shape[1]<=k:return old(logits,visible_blocks,token_topk,compress_ratio,block_indices,topk_workspace,topk_backend,prefill)
                st['qsa_calls']+=1
                visible=visible_blocks.reshape(-1,1)
                mask=torch.arange(logits.shape[1],device=logits.device)[None,:]>=visible
                chosen=torch.argsort(logits.masked_fill(mask,-float('inf')),dim=1,descending=True,stable=True)[:,:k]
                block_indices.copy_(chosen.masked_fill(chosen>=visible,-1))
            ops._topk=stable
        return
    if action=='admit':
        mode,ts=p
        if st['window'] is None:
            assert st['params']['mode']=='auto' and mode in ('ahead','stripe')
            activate(st,r,mode)
            if st['verify']:record(st)
        return st['window'].admit(ts)
    if action=='end':
        if 'orig_qsa' in st:
            from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops
            ops._topk=st.pop('orig_qsa')
        s=st.get('single')
        try:
            if s:s.flush()
        finally:
            result=original(worker,'end',None)
        result.update(qsa_calls=st['qsa_calls'],policy=st['policy'],shadow=st['shadow'],stats=s.stats if s else {})
        samples=st.pop('samples',[])
        st['single']=None
        if st['verify']:
            result.update(audit=inspect_rows(e,samples,p or []))
            result['hashes']=[t['data'] for t in result['audit']]
            result['shadow']=sum(t['verified'] for t in result['audit'])
            result['captures']=len(samples)
        return result
    raise ValueError(action)

def activate(st,r,mode):
    w=Window(st['e'],dict(st['params'],mode=mode),st['pool'],st['constants'])
    st['window']=w
    st['policy']=mode
    r.model_state.disk_offload_overlap=False
    st['e']._gather_host_rows=w.gather

def record(st):
    e=st['e']
    gather=e._gather_host_rows
    def check(x):
        gather(x)
        buf=e._planes['weight'][1][:len(x)].view(torch.uint8)
        # Snapshot before pinned storage can be reused. Never in timed trials.
        st['samples'].append((x.clone(),buf.clone()))
    e._gather_host_rows=check

def inspect_rows(e,samples,counts):
    # Queued reads are drained by end(). Validate independently, after generation.
    def sha(t):return hashlib.sha256(t.contiguous().numpy()).hexdigest()
    out=[]
    for (x,buf),n in zip(samples,counts):
        k,inv,sh,loc=e._distinct_ids(x.flatten())
        tmp=torch.empty((len(k),256),dtype=torch.uint8)
        e._read_rows('weight',sh,loc,tmp)
        verified=torch.equal(tmp[inv],buf.reshape(-1,256))
        out.append(dict(live=n,total=len(x),ids=sha(x[:n]),data=sha(buf[:n]),
            pad_ids=sha(x[n:]),pad_data=sha(buf[n:]),full=sha(buf),verified=verified))
    return out
