from pathlib import Path as P
import subprocess,itertools,json,time,os,sys,hashlib,fcntl,traceback,statistics as st,csv,contextlib
N=P(__file__).resolve().parent
pair='45'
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
modes=['pr66464','pr66941','window1','direct','stream','compact','reuse']
sm=[];tasks=[]
for n,c,b,share in [(2048,512,2,0),(2048,512,2,.5),(4096,512,1,0),(4096,1024,2,0),(2048,256,4,0),(8192,512,1,0),(8192,1024,1,0),(4096,1024,4,.5),(4096,1024,4,0),(4096,256,2,0),(4096,2048,2,0),(4096,4096,1,0)]:
 for smoke in [True,False]:
    if smoke and (n,c,b,share)!=(2048,512,2,0):continue
    (sm if smoke else tasks).append(dict(job=('smfast_' if smoke else 'fast_')+f'{n}_{c}_{b}_{share}',study='P',length=n,chunk=c,batch=b,threads=8,bank='new',share=share,modes=modes,smoke=smoke,pairs=1 if smoke else 10,docs=[[2,5,8,11][:b]] if smoke or n>4096 else [[2,5,8,11][:b],[1,4,7,10][:b]]))
plan=N/('fast'+pair+'.plan.json')
if plan.exists():assert read(plan)==sm+tasks
else:save(plan,sm+tasks)
def done(j):return N/(j['job']+'.done')
def state(status,**kw):
 data=dict(time=time.strftime('%F %T'),status=status,pid=os.getpid(),pair=pair,finished=sum(done(j).exists() for j in tasks),total=len(tasks),smoke=sum(done(j).exists() for j in sm),smoke_total=len(sm),timings_ceiling=sum(j['pairs']*len(j['modes'])*len(j['docs']) for j in tasks),**kw)
 print(data,flush=True);save(N/('fast'+pair+'.json'),data)
def validate(j):
 tag=j['job']
 rows=[json.loads(l) for l in (N/(tag+'.jsonl')).read_text().splitlines()]
 out=[]
 for d in range(len(j['docs'])):
    sel=[r for r in rows if r['doc']==d]
    checks={r['mode']:r for r in sel if r['rep']==-3}
    assert set(checks)==set(modes)
    def data(m):return [r for r in sel if r['mode']==m and r['rep']>=0]
    for m in modes:
        a=data(m);b=data('pr66464');test=checks[m]
        assert [x['rep'] for x in a]==list(range(j['pairs']))
        assert all(x['tokens']==checks['pr66464']['tokens'] for x in a)
        gains=[100*(1-x['ms']/y['ms']) for x,y in zip(a,b)]
        vs=[100*(1-x['ms']/y['ms']) for x,y in zip(a,data('pr66941'))]
        direct=[100*(1-x['ms']/y['ms']) for x,y in zip(a,data('window1'))]
        out.append(dict(vs_window1=st.median(direct),wins_window1=sum(g>0 for g in direct),submitted_rows=test.get('submitted_rows',''),reader_ms=st.median(x.get('producer_ms',0) for x in a),worker_wait_ms=st.median(max(w['wait_ms'] for w in x['workers']) for x in a),tag=tag,doc=d,mode=m,ms=st.median(x['ms'] for x in a),ttft=st.median(st.median(x['ttft'].values()) for x in a),vs66464=st.median(gains),vs66941=st.median(vs),wins66464=sum(g>0 for g in gains),wins66941=sum(g>0 for g in vs),pairs=len(a),exact=test.get('hash_match',True),backend=test['backend'],pages=test['unique_file_pages'],window=test['window']))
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
 files=[(P('experiment.py'),N/'fast_driver.py','3b2a749b5f9c402611a9c5fd0a4b47697238023476994a3536ddc9aa6e07a38e' if isP else '52a56ca2b2f0b46b045d13e1addcd1218d789ca9efa1bc7251fc7e7ed3341c18'),(P('experiment_worker.py'),N/'worker.py','2362d10b9021438abfd58e59ea54199fbff4518e1e52d527b7f1ad403d6c2292' if isP else '246c8f6073da0b4f0e7eca3dc693602989c176b2ad196b853da9bb6c8b49427e')]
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
        run(j)
 state('smoke_ok' if '--smoke' in sys.argv else 'completed_resident')
except BaseException as ex:
 state('blocked',error=repr(ex));raise
