from common import *
from vllm import SamplingParams
import sys,tempfile,concurrent.futures as cf,traceback,os
N=Path('/opt/flashple/evaluations/qwen4_ple_p15_s1_20261215')
D=N.parent/'qwen4_pq_s1_20261215'
E=N.parent/'qwen4_eng_s1_20261215'
for f in [E,N]:
    if str(f) not in sys.path:sys.path.insert(0,str(f))
def run(llm,j):
    try:execute(llm,j)
    except Exception:
        (N/(j['job']+'.error')).write_text(traceback.format_exc());traceback.print_exc()
def execute(llm,j):
    from hple import History,Reader,clock,read_bytes,workload,ordered
    from stage_pr import Stage
    tag=j['job'];b=j['batch'];c=j['chunk'];L=j['length'];step=b*c;total=L*b
    assert step<=4096 and L%c==0 and total<=32768 and L<=8192
    first,second=workload(j,json.loads((D/'unseen.json').read_bytes()),ids)
    eng=llm.llm_engine
    assert not eng.has_unfinished_requests()
    sch=eng.engine_core.engine_core.scheduler
    cfg=sch.scheduler_config
    orig=cfg.long_prefill_token_threshold,sch.max_num_scheduled_tokens,cfg.max_num_batched_tokens
    rpc=llm.collective_rpc
    def send(method,**kw):return rpc('local_config',args=(method,kw))
    sp=SamplingParams(temperature=0,max_tokens=1,ignore_eos=True,detokenize=False)
    tb=table()
    stage=Stage(F,len(tb),step,8)
    reader=Reader(stage._fds['table'],step)
    history=None
    setup=False
    try:
      cfg.long_prefill_token_threshold=c
      sch.max_num_scheduled_tokens=step;cfg.max_num_batched_tokens=step
      rpc('bench_configure',args=('baseline|stable',False))
      with tempfile.NamedTemporaryFile(dir='/dev/shm',prefix='histple-') as tmp,cf.ThreadPoolExecutor(1) as pool:
        tmp.truncate(4096+total*4224)
        def mm(dtype,off,shape):return np.memmap(tmp.name,mode='r+',dtype=dtype,offset=off,shape=shape)
        meta=mm('i',0,(64,));out=mm('h',4096,(total,2048));keys=mm('int64',4096+total*4096,(total,16))
        assert sorted(send('setup',buf=tmp.name,capacity=total))==[0,1];setup=True
        def once(ts,mode,rep):
            check=rep<=-3;meta[:]=0
            send('before',mode=mode,verify=check,q=False,step=step)
            tokens={};ttft={};nr=0;fut=None
            initial=read_bytes();start=clock()
            try:
                a=ordered(ts,ids,c);keys[:]=a
                fut=pool.submit(reader.fill,a,out,meta,step,b,mode,history,tb)
                for i,t in enumerate(ts):eng.add_request(str(i),{'prompt_token_ids':t},sp)
                while eng.has_unfinished_requests():
                    for x in eng.step():
                        if x.outputs[0].token_ids:
                            tokens[x.request_id]=x.outputs[0].token_ids[0]
                            ttft[x.request_id]=(clock()-start)*1e3
                    nr+=1
                elapsed=(clock()-start)*1e3
                info=fut.result()
                physical=read_bytes()-initial
            finally:
                meta[3]=1
                if eng.has_unfinished_requests():eng.abort_request([str(i) for i in range(b)])
                workers=send('after')
                if fut:fut.result()
            assert nr==L//c and len(tokens)==b and len(workers)==2
            assert all(w['pos']==total and w['calls']==nr and w['ids_ok'] for w in workers),workers
            if check:
                assert np.array_equal(out,tb[a].reshape(total,2048))
                assert all(w.get('hash') for w in workers)
            return dict(mode=mode,rep=rep,ms=elapsed,ttft=ttft,tokens=[tokens[str(i)] for i in range(b)],driver_read_bytes=physical,steps=nr,workers=workers,**info)
        def log(row):
            with open(N/(tag+'.jsonl'),'a') as f:f.write(json.dumps(row)+'\n')
        # Capture only the previous request. Every mode starts from that same snapshot.
        seed=once(first,'joint',-5)
        history=History(keys,out,j['mib'])
        seed.update(build_ms=history.built_ms,cache_bytes=history.nbytes,valid_rows=history.rows)
        log(seed)
        modes=j['modes']
        for rep in range(-3,j['pairs']):
            seq=modes if rep<0 or rep%2==0 else list(reversed(modes))
            shift=max(0,rep)//2%len(seq);seq=seq[shift:]+seq[:shift]
            for mode in seq:
                row=once(second,mode,rep)
                if rep==-3:
                    hashes=[v['hash'] for v in row['workers']]
                    if mode==modes[0]:ref=hashes;gold=row['tokens']
                    row['hash_match']=hashes==ref
                log(row)
                assert row['tokens']==gold and row.get('hash_match',True),(tag,mode,rep)
    finally:
        cfg.long_prefill_token_threshold,sch.max_num_scheduled_tokens,cfg.max_num_batched_tokens=orig
        stage.close()
        if setup:send('restore')
