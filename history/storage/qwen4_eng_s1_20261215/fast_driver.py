from common import *
from vllm import SamplingParams
import concurrent.futures as cf,ctypes as C,tempfile,os,traceback,math
N=Path('/opt/flashple/evaluations/qwen4_eng_s1_20261215')
def run(llm,job):
    # Never let a validation failure tear down a resident engine.
    try:execute(llm,job)
    except Exception:
        (N/(job['job']+'.error')).write_text(traceback.format_exc())
        traceback.print_exc()

def execute(llm,j):
    tag=j['job'];q=j['study']=='Q';b=j['batch'];c=j['chunk'];step=c*b
    L=j['length'];total=L*b;steps=L//c;threads=j['threads']
    assert 0<step<=4096 and L%c==0 and L<=8192 and total<=32768
    assert not q
    import sys
    if str(N) not in sys.path:sys.path.insert(0,str(N))
    from stage_pr import Stage
    from pipeline import producer
    fan=C.CDLL(str(N.parent/'qwen4_pq_s1_20261215'/'fanpq.so'))
    tb=table()
    stage=Stage(F,len(tb),total,threads)
    import torch
    corpus=json.loads((N.parent/'qwen4_pq_s1_20261215'/'unseen.json').read_bytes()) if j['bank']=='new' else docs
    engine=llm.llm_engine
    assert not engine.has_unfinished_requests()
    sch=engine.engine_core.engine_core.scheduler
    orig=(sch.scheduler_config.long_prefill_token_threshold,sch.max_num_scheduled_tokens,sch.scheduler_config.max_num_batched_tokens)
    sch.scheduler_config.long_prefill_token_threshold=c
    sch.max_num_scheduled_tokens=step
    sch.scheduler_config.max_num_batched_tokens=step
    rpc=llm.collective_rpc
    def send(method,**kw):return rpc('local_config',args=(method,kw))
    sp=SamplingParams(temperature=0,max_tokens=1,ignore_eos=True,detokenize=False)
    tb=table()
    def ptr(x):return C.c_void_p(x.ctypes.data)
    def log(d):
        with (N/(tag+'.jsonl')).open('a') as f:f.write(json.dumps(d)+'\n')
    def trial(ts,m,rep,k,buf,pool):
        check=rep==-3;meta,data,keys,cap=buf
        meta[:]=0
        dump=f'{tag}_d{k}_{m}' if q and check else None
        rpc('bench_configure',args=('baseline' if m=='stock' else 'baseline|stable',False))
        send('before',mode=m,verify=check,q=q,dump=dump,step=step)
        idsout={};lat={};nr=0;future=None;info={}
        start=time.monotonic()
        try:
            a=np.stack([ids(t).reshape(steps,c,16) for t in ts],axis=1).reshape(total,16)
            keys[:]=a
            inp=torch.from_numpy(a)
            stage._overlap=m=='pr66941'
            def gather(start,width):
                stage._gather_host_rows(inp[start:start+width])
                data[start:start+width]=stage.host[:width].view(width,2048).numpy()
            def fill():
                reads=fan.fanpq(bytes(F),ptr(a),a.size,total,ptr(data),ptr(meta),threads,None,0,0,c)
                assert reads>0 and meta[0]==total
                return dict(pages=reads)
            if m in ('direct','stream','compact','reuse'):
                future=pool.submit(producer,m,stage,a,data,meta,step,tb)
            if m in ('window1','window2','window4'):
                width=min(total,step*int(m[-1]))
                future=pool.submit(gather,0,width)
            for i,t in enumerate(ts):engine.add_request(str(i),{'prompt_token_ids':t},sp)
            while engine.has_unfinished_requests():
                st=time.monotonic()
                i=nr*step
                if m in ('pr66464','pr66941'):
                    gather(i,step)
                    meta[0]=i+step
                    if stage._overlap and i+step<total:
                        stage._next_ids[:step].copy_(inp[i+step:i+step+step])
                        stage.start_next_read(step)
                if m in ('window1','window2','window4') and i%width==0:
                    future.result()
                    meta[0]=min(i+width,total)
                    future=pool.submit(gather,i+width,min(total-i-width,width)) if i+width<total else None
                for out in engine.step():
                    if out.outputs[0].token_ids:
                        idsout[out.request_id]=list(out.outputs[0].token_ids)
                        lat[out.request_id]=(time.monotonic()-start)*1e3
                nr+=1;meta[4]=int(1e6*(time.monotonic()-st))
            elapsed=(time.monotonic()-start)*1000
            if future:info=future.result() or {}
            if check:
                assert np.array_equal(data[:total],tb[a].reshape(total,2048))
                w={'p03':total,'window2':step*2,'window4':step*4}.get(m,step)
                info['unique_file_pages']=sum(len(np.unique(a[i:i+w]>>4)) for i in range(0,total,w))
                if m=='reuse': info['unique_file_pages']=len(np.unique(a>>4))
                info['window']=min(total,w)
                info['backend']='pread' if m=='p03' else stage.backend
        finally:
            if engine.has_unfinished_requests():
                engine.abort_request([str(i) for i in range(b)])
            meta[3]=1
            workers=send('after')
            if future is not None:future.result()
        assert len(idsout)==b and nr==steps and all(len(x)==1 for x in idsout.values()),(nr,steps,idsout)
        assert len(workers)==2 and all(w['pos']==total and w['calls']==nr and w['ids_ok'] for w in workers),workers
        if m=='stock':assert all(w['backend']=='_topk' for w in workers),workers
        row=dict(doc=k,rep=rep,mode=m,ms=elapsed,ttft=lat,tokens=[idsout[str(i)][0] for i in range(b)],steps=nr,capacity_tokens=cap,payload_bytes=cap*4096,key_bytes=cap*128,workers=workers,**info)
        return row
    current=None
    try:
      rpc('bench_configure',args=('baseline|stable',False))
      import contextlib
      with contextlib.ExitStack() as stack,cf.ThreadPoolExecutor(max_workers=1) as pool:
        buffers={}
        for m in j['modes']+['native']:
            slots={'ring1':1,'ring2':2,'ring4':4,'adaptive':j.get('slots',4)}.get(m,steps)
            cap=min(slots,steps)*step
            if cap in buffers:continue
            tmp=stack.enter_context(tempfile.NamedTemporaryFile(dir='/dev/shm',prefix='pqstudy-'))
            tmp.truncate(4096+cap*4224)
            def mmap(dtype,offset,shape):return np.memmap(tmp.name,mode='r+',dtype=dtype,offset=offset,shape=shape)
            buffers[cap]=(tmp.name,(mmap('i',0,(64,)),mmap('h',4096,(cap,2048)),mmap('int64',4096+cap*4096,(cap,16)),cap))
        current=None
        for k,ix in enumerate(j['docs']):
            ts=[corpus[i]['ids'][:L] for i in ix]
            assert len(ts)==b and all(len(t)==L for t in ts)
            if j.get('share',0):
                s=int(j['share']*L)
                ts=[ts[0][:s]+t[s:] for t in ts]
            if q:
                for _,(_,a,ka,_) in buffers.values():
                    ka[:]=ids(ts[0]);a[:]=tb[ka].reshape(total,2048)
            def one(m,rep):
                nonlocal current
                cap=min({'ring1':1,'ring2':2,'ring4':4,'adaptive':j.get('slots',4)}.get(m,steps),steps)*step
                path,buf=buffers[cap]
                if current!=path:
                    assert sorted(send('setup',buf=path,capacity=cap))==[0,1]
                    current=path
                row=trial(ts,m,rep,k,buf,pool)
                if rep==-3:
                    hs=[v.get('hash') for v in row['workers']]
                    assert all(hs)
                    if m!='pr66464':
                        row['hash_match']=hs==[v['hash'] for v in base['workers']]
                        if q:
                            def loadscore(key):
                                a=np.load(N/f'{tag}_d{k}_{key}.npy').astype('float64')
                                return a.reshape(-1,a.shape[-1])[-b:]
                            a=loadscore('stable');y=loadscore(m)
                            def lp(x):
                                z=x-x.max(-1,keepdims=True)
                                return z-np.log(np.exp(z).sum(-1,keepdims=True))
                            la=lp(a)
                            row['kl']=float((np.exp(la)*(la-lp(y))).sum(-1).mean())
                            row['max_abs']=float(np.max(abs(a-y)))
                            assert np.isfinite(row['kl'])
                log(row)
                if rep!=-3 or m!='pr66464':
                    assert row['tokens']==base['tokens'] and row.get('hash_match',True),(m,rep,'mismatch')
                return row
            base=one('pr66464',-3)
            good=j['modes']
            for m in good[1:]:one(m,-3)
            for r in range(-2,j['pairs']):
                ring=good if r%2==0 else good[::-1]
                for i in range(len(ring)):one(ring[(i+k+r//2)%len(ring)],r)
    finally:
        stage.close()
        sch.scheduler_config.long_prefill_token_threshold,sch.max_num_scheduled_tokens,sch.scheduler_config.max_num_batched_tokens=orig
        rpc('bench_configure',args=('baseline|stable',False))
        if current is not None:send('restore')
