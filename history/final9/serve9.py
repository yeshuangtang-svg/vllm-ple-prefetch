import srv4 as s,os,sys,time,json,random,fcntl,subprocess as sp
from pathlib import Path
D=Path.cwd()
kind,label,arm,n=sys.argv[1:]
assert kind in ['short','long'] and arm in ['A','Bdirect','F','C','P']
s.kind=kind;s.arm=arm;s.T=D/label
s.tree=lambda key: D.parent/'serving_1218'/'pr' if key=='Bdirect' else D/('base' if key=='A' else 'main')
assert (D/'private.ok').exists()
wanted=['long00','long01','long02','reorder','split'] if kind=='long' else ['serve000','serve006','serve010','serve015','serve020','serve029']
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
        if kind=='short' and label.startswith('r1'):
            from serial5 import verify
            verify(s,cases)
            if arm not in ('Bdirect','A') and (D/'r1_short_A/serial.jsonl').exists():
                def outputs(p):
                    return {(r['tag'],r['i'],r['input']):r['output'] for r in map(json.loads,p.read_text().splitlines())}
                ref=outputs(D/'r1_short_A/serial.jsonl')
                now=outputs(s.T/'serial.jsonl')
                assert now.keys()==ref.keys()
                diff=[k for k in ref if ref[k]!=now[k]]
                print('SERIAL DIFF',diff,flush=True)
                (s.T/'serial_diff.json').write_text(json.dumps(diff))
        for rep in range(-2,int(n)):
            order=wanted.copy()
            random.Random(315+rep+(40 if label.startswith('r2') else 0)).shuffle(order)
            for tag in order:
                j=cases[tag]
                for state in (['cold','warm'] if arm in ('A','F') else ['direct']):
                    s.trial(j,rep,state)
        metrics('end')
        if label=='r2_short_P':
            from stress import run
            run(s)
            metrics('after_stress')
    assert len((s.T/'timings.jsonl').read_text().splitlines())==len(wanted)*(int(n)+2)*(2 if arm in ('A','F') else 1)
    (s.T/'complete').touch()
finally:
    if p.poll() is None:
        p.terminate()
        try:p.wait(timeout=75)
        except sp.TimeoutExpired:p.kill();p.wait()
print('DONE',label)
