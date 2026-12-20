import json,os,time,random,struct,mmap,hashlib
from common import D,U,exclusive,record,quiet,sample,io
F=D/'fixed'
def main():
    from vllm import LLM,SamplingParams
    import vllm
    assert '/serve_fixed/' in vllm.__file__,vllm.__file__
    cfg=json.loads((F/'cfg.json').read_text())
    with exclusive('load_fixed'):
        llm=LLM(**cfg)
    eng=llm.llm_engine
    sch=eng.engine_core.engine_core.scheduler
    with (F/'control').open('r+b') as f:ctl=mmap.mmap(f.fileno(),0)
    def run(seq,ts,gap=0,new=1):
        struct.pack_into('<Q',ctl,0,seq)
        orig=sch.schedule
        trace=[]
        def log(*a,**kw):
            z=orig(*a,**kw)
            trace.append([(str(k).split('-')[0],int(v)) for k,v in z.num_scheduled_tokens.items()])
            return z
        sch.schedule=log
        begin=time.perf_counter_ns();first={}
        sp=SamplingParams(temperature=0,ignore_eos=True,max_tokens=new,detokenize=False)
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
        assert all(len(y)==new for y in outs)
        workers=[struct.unpack_from('<10Q',ctl,4096*(k+1)) for k in range(2)]
        assert all(w[0]==seq and w[1] and (not seq&4 or w[1]==w[9]) for w in workers)
        raw=dict(seq=seq,trace=trace,output=[hashlib.sha256(bytes(str(z),'utf8')).hexdigest() for z in outs],workers=workers,ms=(time.perf_counter_ns()-begin)/1e6,ttft=list(first.values()))
        record(F/'runs.jsonl',raw)
        return raw
    it=0
    plan={j['tag']:j for j in json.loads((D/'plan.json').read_text())}
    def check(tag,ts):
        nonlocal it
        ref=None
        for arm in range(4):
            it+=1
            z=run(it*32+12+arm+(16 if not arm else 0),ts,new=8)
            def read(k,name):
                return [v[1:] for v in map(json.loads,(F/f'{name}{k}.jsonl').read_text().splitlines()) if v[0]==z['seq']]
            obs=[read(r,t) for r in (0,1) for t in ('ids','steps')]
            if arm==0:ref=z,obs
            eq=dict(tokens=z['output']==ref[0]['output'],sched=z['trace']==ref[0]['trace'],ids_weights=obs[::2]==ref[1][::2],logits=obs[1::2]==ref[1][1::2])
            record(F/'checks.jsonl',dict(tag=tag,arm=arm,seq=z['seq'],**eq))
            print('CHECK',tag,arm,z['workers'][0],eq,flush=True)
            assert all(eq.values()) and all(obs)
            if arm:assert all(w[3]>0 and (w[4]>0 or (arm==1 and w[6]==0)) and (arm!=3 or w[7]>0) for w in z['workers']),z['workers']
    with exclusive('smoke'):
        check('smoke',[[248044 if i in (8190,25) else 200+(i*437)%19100 for i in range(9216)]])
    (F/'smoke.done').touch()
    sets={}
    for tag in ['long00','long01','long04','long02']:
        j=plan[tag];rng=random.Random(j['seed'])
        ts=[[rng.randrange(200,20000) for _ in range(j['length'])] for _ in range(j['batch'])]
        assert hashlib.sha256(json.dumps(ts,separators=(',',':')).encode()).hexdigest()==j['sha256']
        sets[tag]=ts
        with exclusive(tag+'_checks'):check(tag,ts)
    (F/'quality.done').touch()
    for tag,ts in sets.items():
        for rep in range(-2,12):
            order=['ABDC','BCAD','CDBA','DACB'][rep%4]
            with exclusive(tag+str(rep)):
                ok=quiet()
                for c in order:
                    arm='ABCD'.index(c);it+=1
                    before=io(F)
                    z=run(it*32+arm,ts,new=8)
                    z.update(before=before,after=io(F))
                    record(F/'perf.jsonl',dict(tag=tag,arm=c,rep=rep,quiet=ok,**z))
                    if arm:assert all(w[3]>0 and (w[4]>0 or (arm==1 and w[6]==0)) for w in z['workers'])
            print('PERF',tag,rep,order,time.strftime('%T'),flush=True)
        (F/(tag+'.done')).touch()
    (F/'complete').touch()
if __name__=='__main__':main()
