from pathlib import Path as P
import subprocess,itertools,json,time,os,sys,hashlib,fcntl,traceback,statistics as st,csv,contextlib
N=P(__file__).resolve().parent
pair='67'
assert pair in ['45','67']
R=N.parent/('qwen4_local_s1_20261214_'+pair)
D=N.parent/'qwen4_local_s1_20261214_deep'
isP=pair=='45'
lock=(N.parent/'qwen4_pq_s1_20261215'/('route'+pair+'.lock')).open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.chdir(R)
def write(p,raw):
 z=p.with_name(p.name+'.pqtmp');z.write_bytes(raw);z.replace(p)
def save(p,x):write(p,json.dumps(x,ensure_ascii=False).encode())
def read(p):return json.loads(p.read_bytes())
def ready():
 pid=int(P('duo.pid').read_text())
 assert P('/proc/%d/cwd'%pid).resolve()==R
 return P('duo.state').read_text().strip()
def stopped():return any(p.exists() for p in [R/'PAUSE',N/'PAUSE',N/('PAUSE'+pair)])
sm=[];tasks=[];seen=set()
def case(L,c,doc,k,where,b=1,share=0,mib=32,smoke=False):
    assert b*c<=4096 and L*b<=32768
    study='P15' if b==1 else 'P16'
    tag=('sm_' if smoke else '')+study+f'_L{L}_C{c}_d{doc}_e{k}_{where}_b{b}_s{int(share*1000)}_m{mib}'
    if tag in seen:return
    seen.add(tag)
    modes=['joint','combined'] if b==1 else ['split','joint','prior','combined']
    ds=[i*3+{2048:0,4096:1,8192:2}[L] for i in range(4)]
    docidx=[ds[(doc+i)%4] for i in range(b)]
    (sm if smoke else tasks).append(dict(job=tag,study=study,length=L,chunk=c,docs=docidx,edit=k,where=where,batch=b,share=share,mib=mib,modes=modes,smoke=smoke,pairs=1 if smoke else 10))
for smoke in [True,False]:
 case(2048,512,0,100,'middle',smoke=smoke)
 case(2048,512,0,100,'middle',2,.5,smoke=smoke)
for doc in range(4):
 for where in ['head','middle','tail']:
    case(2048,512,doc,100,where)
 for s in [0,.5,.875]:case(2048,512,doc,100,'middle',4,s)
for L,c in [(4096,512),(8192,1024),(2048,512)]:
 for k in [0,round(.01*L),round(.05*L),round(.10*L),round(.25*L),L//2,L]:
    for where in (['head'] if k in (0,L) else ['head','middle','tail']):
        for d in (0,2):case(L,c,d,k,where)
 for b in (2,4):
    for s in [0,.5,.875]:
        for pos in ('head','middle','tail'):case(L,c,0,round(.05*L),pos,b,s)
for c in [128,256,512,1024,2048]:
 for d in (0,1,2,3):case(2048,c,d,100,'middle')
for m in (1,4,8,16,32,64):
 for d in (0,2):
    case(8192,1024,d,410,'middle',mib=m)
    case(4096,512,d,205,'quarter',4,.5,m)
plan=N/('history'+pair+'.plan.json')
if plan.exists():assert read(plan)==sm+tasks
else:save(plan,sm+tasks)
def done(j):return N/(j['job']+'.done')
def state(status,**kw):
 data=dict(time=time.strftime('%F %T'),status=status,pid=os.getpid(),pair=pair,finished=sum(done(j).exists() for j in tasks),total=len(tasks),smoke=sum(done(j).exists() for j in sm),smoke_total=len(sm),timings_ceiling=sum(j['pairs']*len(j['modes'])*len(j['docs']) for j in tasks),**kw)
 print(data,flush=True);save(N/('history'+pair+'.json'),data)
def validate(j):
 tag=j['job']
 rows=[json.loads(l) for l in (N/(tag+'.jsonl')).read_text().splitlines()]
 out=[]
 rows0={(r['rep'],r['mode']):r for r in rows}
 for m in j['modes']:
    assert rows0[-3,m]['hash_match']
    for r in range(j['pairs']):
        a=rows0[r,m];ref=rows0[r,j['modes'][0]]
        assert a['tokens']==ref['tokens']
        out.append(dict(job=tag,mode=m,rep=r,ms=a['ms'],ttft=st.median(a['ttft'].values()),driver_read_bytes=a['driver_read_bytes'],submitted=a['submitted'],hit=a['hit'],io_ms=a['io_ms'],wait_ms=max(v['wait_ms'] for v in a['workers']),seed_build_ms=rows[0]['build_ms'],cache_bytes=rows[0]['cache_bytes']))
 with (N/(tag+'.csv')).open('w') as f:
    wr=csv.DictWriter(f,fieldnames=list(out[0]));wr.writeheader();wr.writerows(out)
 done(j).touch()
def run(j):
 if done(j).exists():return
 if stopped():raise KeyboardInterrupt
 tag=j['job']
 assert ready().startswith('ready') and not P('request.json').exists()
 if (N/(tag+'.error')).exists() and not done(j).exists():
    arc=N/('failure_'+str(time.time_ns()))
    arc.mkdir()
    for f in N.glob(tag+'*'):
        if f.is_file() and (f.name.startswith(tag+'.') or f.name.startswith(tag+'_d')): f.rename(arc/f.name)
 assert not (N/(tag+'.jsonl')).exists() and not (N/(tag+'.error')).exists(),tag
 state('smoke' if j['smoke'] else 'running',current=tag)
 raw=N/(tag+'.request')
 save(raw,j)
 os.link(raw,'request.json')
 t=time.monotonic()
 while True:
    cur=ready()
    if cur=='ready after '+tag and not P('request.json').exists() and (N/(tag+'.jsonl')).exists():break
    if cur=='ready after '+tag and (N/(tag+'.error')).exists():break
    if cur.startswith('error') or time.monotonic()-t>10800:raise RuntimeError(cur)
    time.sleep(1)
 if (N/(tag+'.error')).exists():raise RuntimeError((N/(tag+'.error')).read_text()[-450:])
 validate(j)
@contextlib.contextmanager
def plug():
 assert ready().startswith('ready') and not P('request.json').exists()
 files=[(P('experiment.py'),N/'runhistory.py','3b2a749b5f9c402611a9c5fd0a4b47697238023476994a3536ddc9aa6e07a38e' if isP else '52a56ca2b2f0b46b045d13e1addcd1218d789ca9efa1bc7251fc7e7ed3341c18'),(P('experiment_worker.py'),N/'worker.py','2362d10b9021438abfd58e59ea54199fbff4518e1e52d527b7f1ad403d6c2292' if isP else '246c8f6073da0b4f0e7eca3dc693602989c176b2ad196b853da9bb6c8b49427e')]
 orig={}
 for p,s,h in files:
    orig[p]=p.read_bytes()
    assert hashlib.sha256(orig[p]).hexdigest()==h,p
    compile(s.read_bytes(),str(s),'exec')
    write(N/(pair+'_old_'+p.name),orig[p])
 try:
    for p,s,h in files:write(p,s.read_bytes())
    yield
 finally:
    if ready().startswith('ready') and not P('request.json').exists():
        for p,s,h in files:
            if p.read_bytes()==s.read_bytes():write(p,orig[p])
try:
 with plug():
    for j in sm+tasks:
        if '--smoke' in sys.argv and not j['smoke']:break
        if (N/'P17.wait').exists():
            state('p17_window')
            start=time.monotonic()
            while (N/'P17.wait').exists() and time.monotonic()-start<5400:
                if stopped():raise KeyboardInterrupt
                time.sleep(3)
        run(j)
 state('smoke_ok' if '--smoke' in sys.argv else 'completed_resident')
except BaseException as ex:
 state('blocked',error=repr(ex));raise
