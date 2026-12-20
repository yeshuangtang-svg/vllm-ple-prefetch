"""A fresh vLLM engine per source tree. No runtime selection between PLE implementations."""
import os,sys,time,struct,mmap,json,hashlib
from pathlib import Path as P
from cases31 import U,plan,fixed
def main():
    from vllm import LLM,SamplingParams
    import vllm
    kind,arm=sys.argv[1:]
    root=P(os.environ['PLE_PAGE']).parent
    assert P(vllm.__file__).resolve().is_relative_to(P.cwd()/('audit_'+arm)),vllm.__file__
    from conf import config
    cfg=config(kind,'B' if arm=='E' else arm)
    assert cfg['enable_prefix_caching']==cfg['async_scheduling']==False
    assert cfg['tensor_parallel_size']==2 and cfg['dtype']=='bfloat16'
    (root/'cfg.json').write_text(json.dumps(cfg))
    with (root/'control').open('r+b') as f:ctl=mmap.mmap(f.fileno(),0)
    llm=LLM(**cfg)
    eng=llm.llm_engine
    sch=eng.engine_core.engine_core.scheduler
    def execute(seq,j,rep):
        ts,h,at=fixed(j)
        struct.pack_into('<Q',ctl,0,seq)
        orig=sch.schedule
        trace=[]
        def log(*a,**kw):
            z=orig(*a,**kw)
            assert not getattr(z,'preempted_req_ids',None)
            trace.append([(str(k).split('-')[0],int(v)) for k,v in z.num_scheduled_tokens.items()])
            return z
        sch.schedule=log
        sp=SamplingParams(temperature=0,ignore_eos=True,max_tokens=j['new'],detokenize=False)
        i=step=0
        outs=[[] for x in ts]
        try:
            while i<len(ts) or eng.has_unfinished_requests():
                while i<len(ts) and step>=at[i]:
                    eng.add_request(str(i),{'prompt_token_ids':ts[i]},sp)
                    i+=1
                if eng.has_unfinished_requests():
                    for x in eng.step():
                        if x.outputs and x.outputs[0].token_ids:
                            outs[int(x.request_id)]=list(x.outputs[0].token_ids)
                step+=1
                assert step<320
        finally:sch.schedule=orig
        assert all(len(y)==j['new'] for y in outs)
        row=dict(tag=j['tag'],seq=seq,rep=rep,input=h,admission=at,trace=trace,output=outs)
        with (root/'runs.jsonl').open('a') as f:print(json.dumps(row),file=f)
        print('RUN',kind,arm,j['tag'],rep,len(trace),flush=True)
    try:
        for i,j in enumerate(plan(kind)):
            if kind=='short' and j['tag'] not in ('edge512','edge513','serve000','serve009','serve017','serve029'):continue
            for rep in range(2):
                execute(16*(2*i+rep+1)+12,j,rep)
        (root/'complete').touch()
    finally:
        struct.pack_into('<Q',ctl,0,0)
        eng.engine_core.shutdown()
if __name__=='__main__':main()

