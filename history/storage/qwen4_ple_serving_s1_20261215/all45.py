from pathlib import Path as P
import subprocess,itertools,json,time,os,sys,hashlib,fcntl,traceback,statistics as st,csv,contextlib
N=P(__file__).resolve().parent
pair=sys.argv[1]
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
def make45(l,c,t,b,share,smoke=False):
 j=make('P03',l,c,t,b,share,smoke=smoke)
 j['study']='P18';j['job']=j['job'].replace('P03','P18')
 j['modes']=['native','split','joint','step','wide']
 j['docs']=j['docs'][:1 if smoke else 2]
 return j
sm=[make45(2048,512,8,2,.5,True),make45(2048,256,16,8,0,True)]
tasks=[make45(l,c,t,b,s) for l,c in [(2048,512),(4096,512),(2048,256),(8192,1024),(4096,1024),(2048,128),(4096,256)] for t,s,b in itertools.product((8,16,4),(0,.5,.875),(2,4,8)) if b*c<=4096 and b*l<=32768 and (b<8 or l==2048)]
tasks=list({j['job']:j for j in tasks}.values())
plan=N/('route'+pair+'.plan.json')
if plan.exists():assert read(plan)==sm+tasks
else:save(plan,sm+tasks)
original=tasks
def live(l,b,c,gap,share,new,t,smoke=False):
    label='P19' if share==0 else 'P20'
    tag=('smk_' if smoke else '')+f'{label}_l{l}_b{b}_c{c}_g{gap}_s{int(share*1000)}_o{new}_t{t}'
    lens=[l if i%2==0 else l//2 for i in range(b)]
    return dict(job=tag,study=label,length=l,batch=b,chunk=c,threads=t,at=[i*gap for i in range(b)],lens=lens,docs=[(i%4)*3+(l>2048) for i in range(b)],share=share,new=new,smoke=smoke,modes=['native','ahead','compact'],pairs=1 if smoke else 10)
sm+=[live(1024,2,256,1,0,4,8,True),live(1024,4,256,2,.875,8,16,True)]
service=[live(l,b,c,g,s,o,t) for l,b,c,o in [(1024,4,256,8),(2048,4,512,16),(4096,2,512,16),(2048,8,512,8),(2048,2,256,32)] for t,g,s in itertools.product([16,8],[1,3],[0,.5,.875])]
tasks=[]
for i in range(max(len(service),len(original))):
    if i<len(service):tasks.append(service[i])
    if i<len(original):tasks.append(original[i])
save(N/'all45.plan.json',sm+tasks)
def done(j):return N/(j['job']+'.done')
def state(status,**kw):
 data=dict(time=time.strftime('%F %T'),status=status,pid=os.getpid(),pair=pair,finished=sum(done(j).exists() for j in tasks),total=len(tasks),smoke=sum(done(j).exists() for j in sm),smoke_total=len(sm),timings_ceiling=sum(j['pairs']*len(j['modes'])*(len(j['docs']) if j['study']=='P18' else 1) for j in tasks),**kw)
 print(data,flush=True);save(N/('all'+pair+'.json'),data)
def validate_live(j):
 tag=j['job']
 rows=[json.loads(x) for x in (N/(tag+'.jsonl')).read_text().splitlines()]
 records={(r['rep'],r['mode']):r for r in rows}
 out=[]
 for mode in j['modes']:
    check=records[-3,mode]
    assert check['hash_match'] and all(w['ids_ok'] for w in check['workers'])
    for rep in range(j['pairs']):
        r=records[rep,mode];native=records[rep,'native']
        assert r['tokens']==native['tokens'] and r['trace']==native['trace']
        out.append(dict(tag=tag,mode=mode,rep=rep,ms=r['ms'],gain=100*(1-r['ms']/native['ms']),ttft=st.median(r['ttft']),mixed=r['mixed'],pages=r['pages'] if mode!='native' else '',rows=r['rows'],worker_wait_ms=max(w['wait_ms'] for w in r['workers']),new=j['new']))
 with (N/(tag+'.csv')).open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)
 done(j).touch()
def validate(j):
 if j['study']!='P18':return validate_live(j)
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
        out.append(dict(tag=tag,doc=d,mode=m,ref=ref,ms=med(x['ms'] for x in a),gain=med(gains),wins=sum(g>0 for g in gains),pairs=len(a),exact=test['hash_match'],kl=test.get('kl'),pages=med(x['pages'] for x in a) if m!='native' else '',wait_ms=med(max(w['wait_ms'] for w in x['workers']) for x in a),capacity_tokens=test['capacity_tokens'],calls=sum(w.get('hits',0) for w in test['workers'])))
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
    if cur=='ready after '+tag and not P('request.json').exists() and ((N/(tag+'.jsonl')).exists() or (N/(tag+'.error')).exists()):break
    if cur.startswith('error') or time.monotonic()-t>10800:raise RuntimeError(cur)
    time.sleep(1)
 if (N/(tag+'.error')).exists():raise RuntimeError((N/(tag+'.error')).read_text()[-450:])
 validate(j)
@contextlib.contextmanager
def plug():
 assert ready().startswith('ready') and not P('request.json').exists()
 files=[(P('experiment.py'),N/'bridge.py','3b2a749b5f9c402611a9c5fd0a4b47697238023476994a3536ddc9aa6e07a38e' if isP else '52a56ca2b2f0b46b045d13e1addcd1218d789ca9efa1bc7251fc7e7ed3341c18'),(P('experiment_worker.py'),N/'bridge_worker.py','2362d10b9021438abfd58e59ea54199fbff4518e1e52d527b7f1ad403d6c2292' if isP else '246c8f6073da0b4f0e7eca3dc693602989c176b2ad196b853da9bb6c8b49427e')]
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
assert pair=='45'
try:
 with plug():
    blocked=False
    for j in sm+tasks:
        if j['study']!='P18' and blocked:continue
        try:run(j)
        except Exception:
            if j['study']=='P18' or not ready().startswith('ready'):raise
            blocked=True
            (N/'live_issue.log').write_text(traceback.format_exc())
            state('deferred_live',current=j['job'])
            traceback.print_exc()
 state('partial_resident' if blocked else 'completed_resident')
except BaseException as ex:state('blocked',error=repr(ex));raise
