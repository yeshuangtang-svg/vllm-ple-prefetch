import json,os,time,random,struct,mmap,hashlib
from common import D,U,exclusive,record
F=D/'fixed'
def main():
    from vllm import LLM,SamplingParams
    import vllm
    assert '/serve_fixed/' in vllm.__file__,vllm.__file__
    cfg=json.loads((U/'settings.json').read_text())
    cfg.pop('worker_extension_cls',None)
    cfg['max_num_batched_tokens']=1024
    cfg['compilation_config'].update(cudagraph_capture_sizes=[128,512,1024],max_cudagraph_capture_size=1024)
    (F/'cfg.json').write_text(json.dumps(cfg))
    with exclusive('load_fixed'):
        llm=LLM(**cfg)
    eng=llm.llm_engine
    sch=eng.engine_core.engine_core.scheduler
    with (F/'control').open('r+b') as f:ctl=mmap.mmap(f.fileno(),0)
    cases=[([1536],0),([1536,960,1800,512],0),([1536,1800,720,1700],1),
        ([512]*4,0),([513,1025,1537,1921],1),([1792,896]*4,0),([1920]*4,2),
        ([2000,520,1056,1040],0),([8192],0),([4096,3072],1)]
    def run(seq,ts,gap):
        struct.pack_into('<Q',ctl,0,seq)
        orig=sch.schedule
        trace=[]
        def log(*a,**kw):
            z=orig(*a,**kw)
            trace.append([(str(k).split('-')[0],int(v)) for k,v in z.num_scheduled_tokens.items()])
            return z
        sch.schedule=log
        sp=SamplingParams(temperature=0,ignore_eos=True,max_tokens=8,detokenize=False)
        i=step=0
        outs=[[] for x in ts]
        try:
            while i<len(ts) or eng.has_unfinished_requests():
                while i<len(ts) and step>=gap*i:
                    eng.add_request(str(i),{'prompt_token_ids':ts[i]},sp)
                    i+=1
                for x in eng.step():
                    if x.outputs[0].token_ids:outs[int(x.request_id)]=list(x.outputs[0].token_ids)
                step+=1
                assert step<160
        finally:sch.schedule=orig
        assert all(len(y)==8 for y in outs)
        workers=[struct.unpack_from('<11Q',ctl,4096*(k+1)) for k in range(2)]
        assert all(w[0]==seq and w[1] and w[8] and (not seq&4 or w[1]==w[2]) for w in workers)
        raw=dict(seq=seq,trace=trace,output=outs,workers=workers)
        record(F/'runs.jsonl',raw)
        return raw
    def read(seq,kind):
        return [[a[2:] for a in map(json.loads,(F/f'steps{k}.jsonl').read_text().splitlines()) if a[0]==seq and a[1]==kind] for k in range(2)]
    it=1
    for n,(lens,gap) in enumerate(cases):
        rng=random.Random(27820+n)
        ts=[[rng.randrange(200,20000) for i in range(l)] for l in lens]
        for stable in ([False,True] if max(lens)>2048 else [False]):
            for rep in range(3):
                with exclusive(f'fixed_{n}_{stable}_{rep}'):
                    base=None
                    for arm in [0,0,1,2]:
                        seq=it*16+int(stable)*8+4+arm
                        it+=1
                        r=run(seq,ts,gap)
                        rows=read(seq,'rows')
                        scores=read(seq,'logits')
                        assert all(rows) and any(scores)
                        if base is None:
                            base=(r,rows,scores)
                            continue
                        outcome=dict(case=n,lens=lens,gap=gap,stable=stable,rep=rep,arm=arm,seq=seq,ref=base[0]['seq'],
                                     schedule=r['trace']==base[0]['trace'],rows=rows==base[1],logits=scores==base[2],tokens=r['output']==base[0]['output'])
                        record(F/'quality.jsonl',outcome)
                        if n==0 and rep==0:print('SMOKE',outcome,flush=True)
                time.sleep(.1)
        if n in [0,1,2,3,4,5,7]:
            with exclusive('profile_'+str(n)):
                for rep in range(5):
                    for arm in [0,1,2]:
                        run(it*16+arm,ts,gap)
                        it+=1
        print('AUDITED',n,flush=True)
    (F/'complete').touch()
if __name__=='__main__':main()
