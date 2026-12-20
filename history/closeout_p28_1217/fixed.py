import json,os,time,random,struct,mmap,hashlib
from common import D,U,exclusive,record,quiet,sample,io
F=D/'fixed'
def main():
    from vllm import LLM,SamplingParams
    import vllm
    assert '/serve_fixed/' in vllm.__file__,vllm.__file__
    cfg=json.loads((U/'settings.json').read_text())
    cfg.pop('worker_extension_cls',None)
    cfg.pop('num_gpu_blocks_override',None)
    cfg.update(max_num_batched_tokens=8192,long_prefill_token_threshold=0,max_model_len=131104,gpu_memory_utilization=.82)
    cfg['compilation_config'].update(cudagraph_capture_sizes=[128,512,1024,2048,4096,8192],max_cudagraph_capture_size=8192)
    (F/'cfg.json').write_text(json.dumps(cfg))
    with exclusive('load_fixed'):
        llm=LLM(**cfg)
    eng=llm.llm_engine
    sch=eng.engine_core.engine_core.scheduler
    with (F/'control').open('r+b') as f:ctl=mmap.mmap(f.fileno(),0)
    def run(seq,ts,gap):
        struct.pack_into('<Q',ctl,0,seq)
        orig=sch.schedule
        trace=[]
        def log(*a,**kw):
            z=orig(*a,**kw)
            trace.append([(str(k).split('-')[0],int(v)) for k,v in z.num_scheduled_tokens.items()])
            return z
        sch.schedule=log
        begin=time.perf_counter_ns();first={}
        sp=SamplingParams(temperature=0,ignore_eos=True,max_tokens=8,detokenize=False)
        i=step=0
        outs=[[] for x in ts]
        try:
            while i<len(ts) or eng.has_unfinished_requests():
                while i<len(ts) and step>=gap*i:
                    eng.add_request(str(i),{'prompt_token_ids':ts[i]},sp)
                    i+=1
                for x in eng.step():
                    if x.outputs[0].token_ids:
                        first.setdefault(x.request_id,(time.perf_counter_ns()-begin)/1e6)
                        outs[int(x.request_id)]=list(x.outputs[0].token_ids)
                step+=1
                assert step<160
        finally:sch.schedule=orig
        assert all(len(y)==8 for y in outs)
        workers=[struct.unpack_from('<11Q',ctl,4096*(k+1)) for k in range(2)]
        assert all(w[0]==seq and w[1] and w[8] and (not seq&4 or w[1]==w[2]) for w in workers)
        raw=dict(seq=seq,trace=trace,output=[hashlib.sha256(bytes(str(z),'utf8')).hexdigest() for z in outs],workers=workers,ms=(time.perf_counter_ns()-begin)/1e6,ttft=list(first.values()))
        record(F/'runs.jsonl',raw)
        return raw
    def read(seq,kind):
        return [[a[2:] for a in map(json.loads,(F/f'steps{k}.jsonl').read_text().splitlines()) if a[0]==seq and a[1]==kind] for k in range(2)]
    plan={j['tag']:j for j in json.loads((D/'plan.json').read_text())}
    it=1
    def once(arm,check,stable,ref=False):
        nonlocal it
        seq=it*16+8*int(stable)+4*int(check)+2*int(ref)+arm
        it+=1
        return run(seq,ts,0)
    for tag in ['smoke','long01','long02','long04','long00']:
        if tag=='smoke':ts=[[200+(i*437)%19100 for i in range(9216)]]
        else:
            j=plan[tag];rng=random.Random(j['seed'])
            ts=[[rng.randrange(200,20000) for _ in range(j['length'])] for _ in range(j['batch'])]
            assert hashlib.sha256(json.dumps(ts,separators=(',',':')).encode()).hexdigest()==j['sha256']
        print('BEGIN',tag,time.strftime('%F %T'),flush=True)
        for stable in [True,False]:
            for rep in range(1 if tag=='smoke' else 3):
                with exclusive(f'{tag}_check_{stable}_{rep}'):
                    base=once(0,True,stable,True)
                    for arm in [0,1]:
                        z=once(arm,True,stable)
                        result=dict(tag=tag,stable=stable,rep=rep,arm=arm,ref=base['seq'],seq=z['seq'],
                            schedule=z['trace']==base['trace'],tokens=z['output']==base['output'])
                        for key in ['rows','logits']:
                            a,b=[read(seq,key) for seq in (base['seq'],z['seq'])]
                            assert any(a) and any(b)
                            result[key]=a==b
                            result['first_'+key]=next((i+1 for rank in range(2) for i,(l,r) in enumerate(zip(a[rank],b[rank])) if l!=r),None)
                        if stable:
                            result['stable_calls']=[(F/f'qsa{k}').read_text().splitlines().count(str(z['seq'])) if (F/f'qsa{k}').exists() else 0 for k in range(2)]
                            assert min(result['stable_calls'])>0,'QSA deterministic path did not run'
                        record(F/'quality.jsonl',result)
                        print('CHECK',result,flush=True)
        for rep in range(-2,1 if tag=='smoke' else 12):
            with exclusive(f'{tag}_cpu_{rep}'):
                ok=quiet()
                for arm in ([0,1] if rep%2==0 else [1,0]):
                    before=io(F)
                    z=once(arm,False,False)
                    after=io(F)
                    record(F/'profile.jsonl',dict(tag=tag,arm=arm,rep=rep,seq=z['seq'],quiet=ok,before=before,after=after,ms=z['ms'],ttft=z['ttft']))
        (F/(tag+'.done')).touch()
        print('DONE',tag,flush=True)
    (F/'complete').touch()
if __name__=='__main__':main()
