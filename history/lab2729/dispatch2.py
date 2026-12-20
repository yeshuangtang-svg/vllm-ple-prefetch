import time,os,fcntl,json,collections,traceback,sys
from pathlib import Path
L=Path(__file__).resolve().parent
R=L.parent
lock=(L/'dispatch.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
plan=json.loads((L/'plan.json').read_text())
def read(p):return p.read_text().strip() if p.exists() else ''
def write(p,text):
    q=p.with_suffix('.writing')
    q.write_text(text);q.replace(p)
def alive():
    pid=int(read(R/'engine.pid'))
    assert Path('/proc/%d/cwd'%pid).resolve()==R
    return read(R/'state')
def result(j):
    x=L/'runs'/j['tag']
    if (x/'ok').exists():return 'done'
    if (x/'error').exists():return 'failed'
    return 'incomplete' if x.exists() else 'pending'
def state(status,now=''):
    d={k:collections.Counter(result(j) for j in plan if j['lab']==k) for k in ('P27','P28','P29')}
    info=dict(time=time.strftime('%F %T'),status=status,current=now,counts=d,pid=os.getpid(),engine=alive())
    write(L/'status.json',json.dumps(info))
    print(info,flush=True)
def execute(j):
    tag=j['tag'];p=L/'runs'/tag
    if result(j)=='pending':
        assert alive() in ('completed_resident','ready','failed_resident') and not (R/'run.json').exists()
        task=L/(tag+'.request')
        write(task,json.dumps(dict(lab=2729,task=j)))
        os.link(task,R/'run.json')
    state('executing',tag)
    t=time.monotonic()
    while True:
        time.sleep(1)
        cur=alive()
        if (R/'run.json').exists():continue
        if cur=='completed_resident' and (p/'ok').exists():return
        if cur=='failed_resident':
            msg=read(p/'error')
            if 'AssertionError' in msg and ('schedule/token' in msg or 'staged BF16' in msg or 'actual PLE' in msg):
                print('QUARANTINED',tag,msg[-220:],flush=True)
                if 'schedule/token' not in msg:(L/('STOP_'+j['lab'])).touch()
                return
            raise RuntimeError((tag,msg[-650:]))
        if time.monotonic()-t>5400:raise TimeoutError(tag)
def loop():
    if not (L/'runs'/'smoke_p27'/'ok').exists():raise RuntimeError('P27 smoke')
    while True:
        allowed=[k for k in ('P27','P28','P29') if (L/'runs'/('smoke_'+k.lower())/'ok').exists() and not (L/('STOP_'+k)).exists()]
        if (L/'PAUSE').exists():state('paused_resident');return
        if 'P29' not in allowed and (L/'http.ready').exists() and not (L/'runs'/'smoke_p29').exists():
            j=dict(plan[2],tag='smoke_p29',pairs=1,new=4,length=512)
            assert j['lab']=='P29'
            try:execute(j)
            except Exception:
                if alive()!='failed_resident':raise
                print(traceback.format_exc(),flush=True)
                (L/'STOP_P29').touch()
            continue
        nextjob=next((j for j in plan if j['lab'] in allowed and result(j) in ['incomplete','pending']),None)
        if not nextjob:state('completed_resident' if all(result(j)=='done' for j in plan) else 'partial_resident');return
        execute(nextjob)
        if result(nextjob)=='failed' and nextjob['lab']!='P29':
            reason=read(L/'runs'/nextjob['tag']/'error')
            if 'schedule/token' in reason and nextjob['length']+nextjob['new']-1>2048:
                retry=dict(nextjob,tag=nextjob['tag']+'_stable',stable=True)
                if result(retry)=='pending' and not (L/'STOP_STABLE').exists():execute(retry)
def diagnose():
    ref=next(j for j in plan if j['tag']=='P27_001')
    for name,stable in [('probe_native',False),('probe_stable',True)]:
        j=dict(ref,tag=name,diagnose=True,stable=stable,arms=['pr'],pairs=3)
        if result(j)=='pending':execute(j)
        raw=list(map(json.loads,(L/'runs'/name/'raw.jsonl').read_text().splitlines()))
        report=dict(runs=len(raw),unique_outputs=len(set(x['digest'] for x in raw)),same_trace=all(x['same_schedule'] for x in raw),
            hooks=[x['workers'][0]['qsa_calls'] for x in raw],shadow_rows=[x['workers'][0]['shadow'] for x in raw])
        print('PROBE',name,report,flush=True)
        write(L/(name+'.json'),json.dumps(report))
        if stable and (not min(report['hooks']) or report['unique_outputs']!=1):
            (L/'STOP_STABLE').touch()
            return
    for j in plan:
        if j['lab'] in ('P27','P28') and result(j)=='failed' and j['length']+j['new']-1>2048:
            retry=dict(j,tag=j['tag']+'_stable',stable=True)
            if result(retry)=='pending' and not (L/'STOP_STABLE').exists():execute(retry)
try:
    diagnose()
    loop()
except BaseException:
    traceback.print_exc()
    state('blocked');raise
