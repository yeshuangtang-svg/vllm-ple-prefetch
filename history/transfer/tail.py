from common import *
from vllm import SamplingParams
import os,time,tempfile,ctypes as C,concurrent.futures as cf,traceback
N=Path('/opt/flashple/evaluations/qwen4_flashple_2126_s1_20261216')
def ptr(x):return C.c_void_p(x.ctypes.data)
def run(llm,j):
    try:execute(llm,j)
    except Exception:
        (N/(j['job']+'.error')).write_text(traceback.format_exc())
        traceback.print_exc()
def execute(llm,j):
 tag=j['job'];b=j['batch'];cap=sum(j['lens']);c=j['chunk'];nth=j['threads'];new=j['new']
 corpus=json.loads((N.parent/'qwen4_pq_s1_20261215/unseen.json').read_bytes())
 # The second wave of four uses a disjoint excerpt, never a duplicate of the first.
 ts=[corpus[ix]['ids'][:l] if i<4 else corpus[(i%4)*3+2]['ids'][4096:4096+l] for i,(ix,l) in enumerate(zip(j['docs'],j['lens']))]
 assert cap<=32768 and all(len(t)==l for t,l in zip(ts,j['lens']))
 common=int(min(j['lens'])*j['share'])
 ts=[ts[0][:common]+t[common:] for t in ts]
 arrivals=j['at']
 lib=C.CDLL(str(N/'publish.so'))
 import runpy,collections
 Tail=runpy.run_path(str(N/'tail_cache.py'))['TailCache']
 original=ts[0];L=len(original);a=L//2;n=j['edit']
 repl=corpus[(j['docs'][0]+3)%12]['ids'][112:112+n]
 edited={'replace':original[:a]+repl+original[a+n:],'insert':original[:a]+repl+original[a:],'delete':original[:a]+original[a+n:],'negative':corpus[(j['docs'][0]+3)%12]['ids'][:L],'same':original}[j['op']]
 cap=max(L,len(edited))
 cache=Tail(capacity=j['window'],block=c,strategy='end',shift=True)
 session=object()
 eng=llm.llm_engine
 sch=eng.engine_core.engine_core.scheduler
 assert not eng.has_unfinished_requests()
 cfg=sch.scheduler_config;old=cfg.long_prefill_token_threshold
 saved=(sch.max_num_scheduled_tokens,cfg.max_num_batched_tokens)
 cfg.long_prefill_token_threshold=c
 sch.max_num_scheduled_tokens=cfg.max_num_batched_tokens=j['budget']
 orig=sch.schedule
 def send(m,**kw):return llm.collective_rpc('local_config',args=(m,kw))
 sp=SamplingParams(temperature=0,max_tokens=new,ignore_eos=True,detokenize=False)
 llm.collective_rpc('bench_configure',args=('baseline|stable',False))
 size=1<<(cap*32-1).bit_length()
 setup=False
 try:
  with tempfile.NamedTemporaryFile(dir='/dev/shm',prefix='plelive-') as f,cf.ThreadPoolExecutor(1) as pool:
    f.truncate(4096+cap*4224+4*size)
    def mm(dtype,off,shape):return np.memmap(f.name,mode='r+',dtype=dtype,offset=off,shape=shape)
    meta=mm('i',0,(64,));data=mm('h',4096,(cap*16,128));keys=mm('int64',4096+cap*4096,(cap*16,));slots=mm('i',4096+cap*4224,(size,))
    assert sorted(send('setup',buf=f.name,capacity=cap,size=size))==[0,1];setup=True
    def read(lo,hi):
        tic=time.monotonic();pages=0
        try:
            assert lo==0 and hi%16==0
            for pos in range(0,hi//16,c):
                end=min(hi//16,pos+c)
                dest=data[16*pos:16*end];raw=keys[16*pos:16*end].reshape(-1,16)
                def fetch(x):
                    nonlocal pages
                    z=x.contiguous().numpy()
                    flag=np.zeros(4,'i')
                    v=lib.publish(bytes(F),ptr(z),z.size,cap,ptr(dest),ptr(flag),nth,None,0,0,c)
                    if v<=0 or flag[0]!=z.size:raise RuntimeError((v,z.size,int(flag[0])))
                    pages+=v
                if use:
                    cache.gather(torch.from_numpy(raw),torch.from_numpy(dest).view(-1,16,128),fetch,stats)
                else:
                    fetch(torch.from_numpy(raw));stats['submitted']+=raw.size
                meta[0]=end*16
            return pages,(time.monotonic()-tic)*1000
        except Exception:
            meta[0]=-1;raise
    def once(mode,rep):
        check=rep==-3
        nonlocal stats
        stats=collections.defaultdict(float)
        send('before',mode=mode,verify=check)
        meta[:]=0;futures=[];trace=[];nt=0
        tokens=[[] for _ in ts];first=[None]*b;end=[None]*b;sent=[None]*b
        def schedule(*a,**kw):
            out=orig(*a,**kw);ns=list(out.num_scheduled_tokens.values())
            if ns:
                meta[8]=sum(ns);meta[9]=int(max(ns)>1)
                trace.append(ns)
            return out
        sch.schedule=schedule
        try:
            step=0;nextid=0;start=time.monotonic()
            if use:cache.begin(session,len(ts[0]),0)
            if mode!='native':slots.fill(0)
            while nextid<b or eng.has_unfinished_requests():
                if not eng.has_unfinished_requests() and nextid<b:step=max(step,arrivals[nextid])
                lo=nt;cohort=[]
                while nextid<b and arrivals[nextid]<=step:
                    i=nextid;nextid+=1
                    sent[i]=time.monotonic()
                    eng.add_request(str(i),{'prompt_token_ids':ts[i]},sp)
                    if mode!='native':
                        a=np.ascontiguousarray(ids(ts[i]),dtype=np.int64)
                        cohort.append(a)
                if cohort:
                    # Interleave admitted request slices to match first-use order.
                    if mode=='stripe':
                        a=np.concatenate([v[z:z+c] for z in range(0,max(map(len,cohort)),c) for v in cohort if z<len(v)])
                    else:a=np.concatenate(cohort)
                    nt=lib.admit(ptr(a),a.size,ptr(slots),size-1,ptr(keys),nt,cap*16,0)
                    assert nt>=lo
                if nt>lo:
                    futures.append(pool.submit(read,lo,nt))
                for x in eng.step():
                    i=int(x.request_id)
                    if x.outputs[0].token_ids:
                        tick=time.monotonic()
                        if first[i] is None:first[i]=(tick-sent[i])*1000
                        tokens[i]=list(x.outputs[0].token_ids)
                        end[i]=(tick-sent[i])*1000
                step+=1
                assert step<2048
            for ftr in futures:ftr.result()
            if use:cache.finish(stats)
            elapsed=(time.monotonic()-start)*1000
        finally:
            sch.schedule=orig
            if eng.has_unfinished_requests():eng.abort_request([str(i) for i in range(b)])
            workers=send('after')
            reads=[x.result() for x in futures]
        assert all(len(t)==new for t in tokens),list(map(len,tokens))
        assert all(v['calls']==len(trace) and v['ids_ok'] and v['fallback']==0 for v in workers),workers
        if mode!='native':assert all(v['hits']>0 for v in workers)
        assert max(map(sum,trace))<=j['budget']
        mixed=sum(min(z)==1 and max(z)>1 for z in trace)
        return dict(mode=mode,rep=rep,ms=elapsed,cache_bytes=cache.bytes if use else 0,hits=int(stats['hits']),stats=dict(stats),ttft=first,end=end,tokens=tokens,trace=trace,mixed=mixed,
                    workers=workers,rows=nt,pages=sum(x[0] for x in reads),read_ms=sum(x[1] for x in reads),allocated=cap*4224+4*size+4096)
    stats=None
    for rep in range(-3,j['pairs']):
        order=j['modes'] if rep<0 or rep%2==0 else j['modes'][::-1]
        k=max(rep,0)//2%len(order)
        for m in order[k:]+order[:k]:
            use=m=='tail';cache.reset()
            ts=[original];seed=once(m,rep)
            ts=[edited];r=once(m,rep)
            r['seed_ms']=seed['ms'];r['cycle_ms']=r['ms']+seed['ms'];r['seed_stats']=seed['stats']
            if rep==-3 and m=='plain':ref=r;seedref=seed
            assert seed['tokens']==seedref['tokens']
            if rep==-3:assert [v['hashes'] for v in seed['workers']]==[v['hashes'] for v in seedref['workers']]
            if rep==-3:
                r['hash_match']=all(v['hashes'] and v['hashes']==w['hashes'] for v,w in zip(r['workers'],ref['workers']))
            with (N/(tag+'.jsonl')).open('a') as file:file.write(json.dumps(r)+'\n')
            assert r['tokens']==ref['tokens'] and r['trace']==ref['trace'] and r.get('hash_match',True),(tag,m,rep)
 finally:
    sch.max_num_scheduled_tokens,cfg.max_num_batched_tokens=saved
    cfg.long_prefill_token_threshold=old;sch.schedule=orig
    if setup:send('restore')
