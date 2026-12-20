from common import *
from vllm import SamplingParams
import sys,tempfile,concurrent.futures as cf,traceback,os
N=Path('/opt/flashple/evaluations/qwen4_ple_p15_s1_20261215')
D=N.parent/'qwen4_pq_s1_20261215'
E=N.parent/'qwen4_eng_s1_20261215'
for f in [E,N]:
    if str(f) not in sys.path:sys.path.insert(0,str(f))
def run(llm):
    from hple import History,Reader,clock,read_bytes,workload
    from stage_pr import Stage
    eng=llm.llm_engine
    sch=eng.engine_core.engine_core.scheduler
    orig=sch.schedule
    print("CACHE",str(sch.cache_config)[:1600],flush=True)
    assert sch.cache_config.enable_prefix_caching
    rpc=llm.collective_rpc
    def send(method,**kw):return rpc('local_config',args=(method,kw))
    tb=table()
    step=4096;cap=8192
    stage=Stage(F,len(tb),step,8)
    reader=Reader(stage._fds['table'],step)
    docs=json.loads((D/'unseen.json').read_bytes())
    cases=[]
    for length in (4096,8191,2048):
        for pos in ('tail','head','middle','same','different'):
            cases.append(dict(length=length,batch=1,share=0,chunk=4096,edit=0 if pos=='same' else length if pos=='different' else 100,where=pos if pos in ('tail','middle') else 'head',docs=[{2048:0,4096:1,8191:2}[length]],label=pos))
    P=Path
    P('apc_plan_v2.json').write_text(json.dumps(cases))
    setup=False
    start_run=clock()
    try:
      rpc('bench_configure',args=('baseline|stable',False))
      with tempfile.NamedTemporaryFile(dir='/dev/shm',prefix='apcple-') as tmp,cf.ThreadPoolExecutor(1) as pool:
        tmp.truncate(4096+cap*4224)
        def mm(dtype,off,shape):return np.memmap(tmp.name,mode='r+',dtype=dtype,offset=off,shape=shape)
        meta=mm('i',0,(64,));out=mm('h',4096,(cap,2048));keys=mm('int64',4096+cap*4096,(cap,16))
        assert sorted(send('setup',apc=True,buf=tmp.name,capacity=cap))==[0,1];setup=True
        def once(t,use,history,check):
            meta[:]=0; scheduled=[];jobs=[];off=None;tok=None;reported=None
            sp=SamplingParams(temperature=0,max_tokens=1,ignore_eos=True,detokenize=False,skip_reading_prefix_cache=not use)
            send('before',mode='combined' if history else 'joint',verify=check,q=False,step=step)
            def load(s,n):
                try:
                    missed=reader.fetch(keys[s:s+n],out[s:s+n],history)
                    meta[0]=s+n
                    return missed
                except Exception:
                    meta[0]=-1
                    raise
            def schedule(*args,**kw):
                nonlocal off
                so=orig(*args,**kw)
                n=int(so.total_num_scheduled_tokens)
                if n:
                    if off is None:off=int(so.scheduled_new_reqs[0].num_computed_tokens)
                    s=sum(scheduled);at=off+s
                    assert at+n<=len(t) and n<=step
                    keys[s:s+n]=ids(t[max(0,at-2):at+n])[-n:]
                    meta[8]=s+n
                    jobs.append(pool.submit(load,s,n));scheduled.append(n)
                return so
            sch.schedule=schedule
            try:
                initial=read_bytes();start=clock()
                eng.add_request('one',{'prompt_token_ids':t},sp)
                while eng.has_unfinished_requests():
                    for x in eng.step():
                        if x.outputs[0].token_ids:
                            tok=x.outputs[0].token_ids[0]
                            reported=getattr(x,'num_cached_tokens',None)
                ms=(clock()-start)*1000;physical=read_bytes()-initial
            finally:
                sch.schedule=orig
                workers=send('after')
                reads=sum(f.result() for f in jobs)
            actual=sum(scheduled)
            assert tok is not None and actual+off==len(t) and (use or off==0),(tok,scheduled,off)
            assert all(w['pos']==actual and w['ids_ok'] for w in workers),workers
            if check:
                assert np.array_equal(out[:actual],tb[keys[:actual]].reshape(actual,2048))
                assert all(w.get('hash') for w in workers)
            return dict(ms=ms,token=tok,cached=off,reported=reported,steps=scheduled,submitted=reads,hits=actual*16-reads,driver_read_bytes=physical,hashes=[w.get('hash') for w in workers])
        for j in cases:
            tag='P17_'+str(j['length'])+'_'+j['label']
            if P(tag+'.done').exists():continue
            if clock()-start_run>2660:
                P('apc.incomplete').write_text(tag)
                return
            if P(tag+'.jsonl').exists():
                P(tag+'.jsonl').rename(P(tag+'.partial.'+str(time.time_ns())))
            first,second=workload(j,docs,ids);prev=first[0];target=second[0]
            modes=[(True,False),(True,True),(False,False),(False,True)]
            for rep in range(-3,10):
                ref={}
                for use,enable in (modes if rep<0 or rep%2==0 else modes[::-1]):
                    if clock()-start_run>4270 or P('PAUSE').exists():
                        print('P17_WINDOW_LIMIT',tag,rep);P('apc.incomplete').write_text(tag);return
                    assert eng.reset_prefix_cache() is not False
                    seed=once(prev,False,None,rep==-3)
                    hist=History(keys[:len(prev)],out[:len(prev)],32) if enable else None
                    r=once(target,use,hist,rep==-3)
                    r.update(tag=tag,prefix=use,history=enable,rep=rep,build_ms=hist.built_ms if hist else 0,seed_ms=seed['ms'])
                    print('APC',tag,rep,use,enable,r['cached'],r['token'],round(r['ms'],1),flush=True)
                    with open(tag+'.jsonl','a') as f:f.write(json.dumps(r)+'\n')
                    assert r['reported'] is None or int(r['reported'])==r['cached']
                    key=r['cached'],r['token'],r['hashes']
                    assert ref.setdefault(use,key)==key,(tag,rep,use,key,ref)
                if rep==-3:
                    if j['label']=='tail' and j['length']==4096:assert ref[True][0]>0,ref
                    P('apc_smoke.json').write_text(json.dumps(dict(tag=tag,ref=ref)))
            P(tag+'.done').touch()
    finally:
        sch.schedule=orig
        if setup:send('restore')
        stage.close()
