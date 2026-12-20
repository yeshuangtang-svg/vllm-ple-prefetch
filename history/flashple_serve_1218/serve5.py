import srv4 as s,os,sys,time,json,random,fcntl,subprocess as sp
from pathlib import Path
D=Path.cwd()
kind,label,arm,n=sys.argv[1:]
assert kind in ['short','long'] and arm in ['A','B','Bdirect','C','D']
s.kind=kind;s.arm=arm;s.T=D/label
s.tree=lambda key: {'A':D.parent/'base-afee','B':D/'pr','Bdirect':D/'pr','C':D.parent/'vllm','D':D.parent/'vllm'}[key]
assert s.target.resolve()==D/'bench-view'
wanted=['long01','reorder','split'] if kind=='long' else ['serve000','serve006','serve010','serve015','serve020','serve029']
cases={j['tag']:j for j in s.plan(kind) if j['tag'] in wanted}
assert len(cases)==len(wanted)
for j in cases.values():s.fixed(j)
start=time.time()
p,s.url=s.server(kind,arm)
try:
    s.pids=s.workers(p.pid)
    assert len(s.pids)==2,s.pids
    from observer import watch
    watch(s.T/"nvml.jsonl",s.pids)
    print('READY',label,time.time()-start,s.pids,flush=True)
    (s.T/'jobs.json').write_text(json.dumps(cases))
    def metrics(tag):
        with s.urllib.request.urlopen(s.url+'/metrics',timeout=8) as resp:
            text=resp.read().decode()
        snap=[r for r in text.splitlines() if r.startswith(('vllm:num_preemptions_total','vllm:request_success_total','vllm:prompt_tokens_total','vllm:prefix_cache_hits_total','vllm:generation_tokens_total'))]
        (s.T/(tag+'.metrics')).write_text('\n'.join(snap))
    metrics('start')
    with open(s.U/'accept_p28_1217/nvme2n1.lock','a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        for rep in range(-1,int(n)):
            order=wanted.copy()
            random.Random(315+rep+(40 if label.startswith('r2') else 0)).shuffle(order)
            for tag in order:
                j=cases[tag]
                for state in ['cold','warm']:
                    s.trial(j,rep,state)
        metrics('end')
        if kind=='short' and label.startswith('r2'):
            from serial5 import verify
            verify(s,cases)
    (s.T/'complete').touch()
finally:
    if p.poll() is None:
        p.terminate()
        try:p.wait(timeout=75)
        except sp.TimeoutExpired:p.kill();p.wait()
print('DONE',label)
