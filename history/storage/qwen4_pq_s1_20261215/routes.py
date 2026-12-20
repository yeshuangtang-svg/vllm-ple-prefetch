from pathlib import Path as P
import subprocess,itertools,json,time,os,sys,hashlib,fcntl,traceback,statistics as st,csv,contextlib
N=P(__file__).resolve().parent
pair=sys.argv[1]
assert pair in ['45','67']
R=N.parent/('qwen4_local_s1_20261214_'+pair)
D=N.parent/'qwen4_local_s1_20261214_deep'
isP=pair=='45'
lock=(N/('route'+pair+'.lock')).open('a')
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
def make(study,L,c,t=8,b=1,share=0,bank='new',slots=4,smoke=False,pairs=10):
 if study=='P01':m=['full','ring2','ring4','adaptive']
 elif study=='P02':m=['full','ring1','ring2','ring4']
 elif study=='P03':m=['split','joint','sorted','adaptive']
 else:m=['stable','radix','Q01','Q02_128','Q02_256']
 sizes=[2048,4096,8192] if bank=='new' else [1536,3072,8192]
 ids=[i for i in range(12 if bank=='new' else 18) if sizes[i%3]>=L]
 assert len(ids)>=b and c*b<=4096 and not L%c
 docs=[ids[i:i+b] for i in range(0,len(ids)-b+1,b)]
 if b>1:docs=docs[:3]
 if smoke:docs=docs[:1]
 name=f'{study}_{bank}_l{L}_c{c}_t{t}_b{b}_s{share}_a{slots}'
 return dict(job=('smk_' if smoke else '')+name,study=study,bank=bank,length=L,chunk=c,threads=t,batch=b,share=share,modes=m,slots=slots,docs=docs,smoke=smoke,pairs=1 if smoke else pairs)
if isP:
 sm=[make('P01',2048,256,smoke=True),make('P02',2048,512,smoke=True),make('P03',2048,512,b=2,share=.5,smoke=True),make('P03',2048,256,b=8,smoke=True)]
 tasks=[make('P01',8192,1024),make('P02',4096,512),make('P03',2048,512,b=4,share=.5)]
 for t,c in itertools.product([4,8,16],[512,1024,256,128]):
    for l in (4096,8192):
        for typ in ('P01','P02'):
            tasks.append(make(typ,l,c,t))
    for b in (2,4,8):
        if b*c>4096:continue
        for share in (0,.5,.875):
            tasks.append(make('P03',2048 if b==8 else 4096,c,t,b,share))
 for t,c in itertools.product([4,8,16],[256,512,1024]):
    tasks.append(make('P01',8192,c,t,bank='old',slots=8))
    tasks.append(make('P03',8192,c,t,2,0,bank='old'))
else:
 sm=[make('Q',3072,512,smoke=True),make('Q',8192,4096,smoke=True)]
 tasks=[make('Q',l,c,bank=bank) for l,c,bank in itertools.product([4096,8192,3072,5120,6144,7168],[1024,4096,512,256,128],['new','old']) if not l%c]
tasks=list({j['job']:j for j in tasks}.values())
plan=N/('route'+pair+'.plan.json')
if plan.exists():assert read(plan)==sm+tasks
else:save(plan,sm+tasks)
def done(j):return N/(j['job']+'.done')
def state(status,**kw):
 data=dict(time=time.strftime('%F %T'),status=status,pid=os.getpid(),pair=pair,finished=sum(done(j).exists() for j in tasks),total=len(tasks),smoke=sum(done(j).exists() for j in sm),smoke_total=len(sm),timings_ceiling=sum(j['pairs']*len(j['modes'])*len(j['docs']) for j in tasks),**kw)
 print(data,flush=True);save(N/('route'+pair+'.json'),data)
def validate(j):
 tag=j['job']
 rows=[json.loads(l) for l in (N/(tag+'.jsonl')).read_text().splitlines()]
 out=[]
 for d in range(len(j['docs'])):
    sel=[r for r in rows if r['doc']==d]
    ref=j['modes'][0]
    for m in j['modes']:
        ck=[r for r in sel if r['rep']==-3 and r['mode']==m];assert len(ck)==1
        test=ck[0]
        if any(r['rep']==-4 and r['mode']==m for r in sel):
            assert m=='Q01';continue
        a=[r for r in sel if r['mode']==m and r['rep']>=0]
        b=[r for r in sel if r['mode']==ref and r['rep']>=0]
        assert [x['rep'] for x in a]==list(range(j['pairs']))
        assert all(x['tokens']==test['tokens'] for x in a)
        gains=[100*(1-x['ms']/y['ms']) for x,y in zip(a,b)]
        med=st.median
        out.append(dict(tag=tag,doc=d,mode=m,ref=ref,ms=med(x['ms'] for x in a),gain=med(gains),wins=sum(g>0 for g in gains),pairs=len(a),exact=test['hash_match'],kl=test.get('kl'),pages=med(x['pages'] for x in a) if isP else '',wait_ms=med(max(w['wait_ms'] for w in x['workers']) for x in a),capacity_tokens=test['capacity_tokens'],calls=sum(w.get('hits',0) for w in test['workers'])))
 with (N/(tag+'.csv')).open('w') as f:
    wr=csv.DictWriter(f,fieldnames=list(out[0]));wr.writeheader();wr.writerows(out)
 done(j).touch()
def run(j):
 if done(j).exists():return
 if stopped():raise KeyboardInterrupt
 tag=j['job']
 assert ready().startswith('ready') and not P('request.json').exists()
 assert not (N/(tag+'.jsonl')).exists() and not (N/(tag+'.error')).exists(),tag
 state('smoke' if j['smoke'] else 'running',current=tag)
 raw=N/(tag+'.request')
 save(raw,j)
 os.link(raw,'request.json')
 t=time.monotonic()
 while True:
    cur=ready()
    if cur=='ready after '+tag:break
    if cur.startswith('error') or time.monotonic()-t>10800:raise RuntimeError(cur)
    time.sleep(1)
 if (N/(tag+'.error')).exists():raise RuntimeError((N/(tag+'.error')).read_text()[-450:])
 validate(j)
@contextlib.contextmanager
def plug():
 assert ready().startswith('ready') and not P('request.json').exists()
 files=[(P('experiment.py'),N/'pqd.py','3b2a749b5f9c402611a9c5fd0a4b47697238023476994a3536ddc9aa6e07a38e' if isP else '52a56ca2b2f0b46b045d13e1addcd1218d789ca9efa1bc7251fc7e7ed3341c18'),(P('experiment_worker.py'),N/'pqw.py','2362d10b9021438abfd58e59ea54199fbff4518e1e52d527b7f1ad403d6c2292' if isP else '246c8f6073da0b4f0e7eca3dc693602989c176b2ad196b853da9bb6c8b49427e')]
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
def runall():
 state('waiting')
 if not isP:
    while True:
        if stopped():raise KeyboardInterrupt
        stats=[read(N/('pq'+d+'.json')) for d in '67']
        if all(x['status']=='done' for x in stats):break
        if any(x['status']=='failed' for x in stats):raise ValueError(stats)
        time.sleep(6)
 else:
    # Old queue yields only between fully validated configs, never mid-request.
    marker=D/'PAUSE45'
    own='pq-handoff-'+str(os.getpid())
    if read(D/'45.json')['status']=='running' and '--yield-old' in sys.argv:
        with marker.open('x') as f:f.write(own)
        state('waiting_boundary')
        try:
            while read(D/'45.json')['status']=='running':
                ready();time.sleep(3)
            with (D/'45.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX)
        finally:
            if marker.exists() and marker.read_text()==own:marker.unlink()
    if read(D/'45.json')['status']=='paused' and not marker.exists() and '--yield-old' in sys.argv:
        try:
            with plug():
                for j in sm+tasks[:3]:run(j)
        finally:
            if ready().startswith('ready') and not (D/'PAUSE').exists() and not stopped():
                with (D/'45.log').open('a') as log:
                    subprocess.Popen(['python3','-u','deeprun.py','45'],cwd=D,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                time.sleep(5)
    state('waiting_prior')
    while read(D/'45.json')['status']!='completed_resident':
        if stopped():raise KeyboardInterrupt
        assert read(D/'45.json')['status']=='running',read(D/'45.json')
        ready();time.sleep(10)
 with plug():
    for j in sm+tasks:run(j)
 state('completed_resident')
try:
 if '--plan' in sys.argv:state('planned')
 else:runall()
except KeyboardInterrupt:state('paused')
except BaseException as exc:state('blocked',error=repr(exc));traceback.print_exc();raise
