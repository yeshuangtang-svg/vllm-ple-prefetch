"""Real vLLM OpenAI /v1/completions SSE. Control changes only at drained trial boundaries."""
import random,os,sys,time,json,statistics as st,struct,mmap,itertools,threading,hashlib,urllib.request,urllib.error
from pathlib import Path as P
from concurrent.futures import ThreadPoolExecutor
U=P(os.environ['U']); kind=os.environ['TASK']; D=P(kind)
url=sys.argv[1]
assert url.startswith('http://127.0.0.1:')
with (D/'control').open('r+b') as f:page=mmap.mmap(f.fileno(),0)
clock=time.perf_counter
from common import quiet,exclusive,record,io
modes=['pr','p28','p31']
def sha(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def inputs(j):
    rng=random.Random(j['seed'])
    corpus=json.loads((U.parent/'qwen4_pq_s1_20261215/unseen.json').read_bytes())
    ts=[]
    for i in range(j['batch']):
        n=j['lens'][i] if 'lens' in j else j['length'] if i%2==0 or j['equal'] else j['length']//2
        if j['source']=='doc':
            pos=2173+2399*(i//4)+j['seed']%91
            ids=corpus[(i%4)*3+2]['ids'][pos:pos+n]
        else:ids=[rng.randrange(200,20000) for _ in range(n)]
        assert len(ids)==n and n+j['new']<=131104
        ts.append(ids)
    if j.get('shared'):
        for t in ts:t[:256]=ts[0][:256]
    return ts
def delays(j):
    n=j['batch'];r=random.Random(j['seed']+7)
    if 'arr_ms' in j:return [d/1000 for d in j['arr_ms']]
    if j['arrival']=='burst':return [0.]*n
    if j['arrival']=='waves':return [0. if i<n//2 else .120 for i in range(n)]
    if j['arrival']=='paced':return [i*.055 for i in range(n)]
    return list(itertools.accumulate([0.]+[r.expovariate(25) for _ in range(n-1)]))
def send(seq,n,barrier,offset,epoch):
    body=json.dumps(dict(model='plelab',prompt=seq,temperature=0,max_tokens=n,ignore_eos=True,add_special_tokens=False,
            stream=True,return_token_ids=True,stream_options=dict(include_usage=True))).encode()
    req=urllib.request.Request(url+'/v1/completions',body,{'Content-Type':'application/json'})
    barrier.wait(timeout=20)
    time.sleep(max(0,epoch+offset-clock()))
    started=clock()
    ids=[];times=[];done=False;usage=None
    try:
        with urllib.request.urlopen(req,timeout=300) as response:
            for line in response:
                if not line.startswith(b'data:'):continue
                data=line[5:].strip()
                if data==b'[DONE]':done=True;break
                t=clock();r=json.loads(data)
                if 'error' in r:raise ValueError(str(r['error'])[:400])
                if r.get('usage'):usage=r['usage']
                for c in r.get('choices',[]):
                    add=c.get('token_ids') or []
                    times.extend([t]*len(add));ids+=add
    except urllib.error.HTTPError as e:raise RuntimeError(e.read()[:480]) from e
    assert done and len(ids)==n and usage and usage['prompt_tokens']==len(seq) and usage['completion_tokens']==n,(done,len(ids),n,usage)
    return dict(start=started,first=times[0],last=times[-1],end=clock(),digest=sha(ids),itl=[1000*(b-a) for a,b in zip(times,times[1:])])
def trial(j,ts,arm,rep,jobno):
    check=rep==-3
    seq=(jobno+1)*8+(4 if check else 0)+modes.index(arm)
    struct.pack_into('<Q',page,0,seq)
    delay=delays(j); b=len(ts);gate=threading.Barrier(b+1)
    disk0=io(D)
    with ThreadPoolExecutor(b) as pool:
        t0=clock()+.030
        futures=[pool.submit(send,x,j['new'],gate,d,t0) for x,d in zip(ts,delay)]
        gate.wait(timeout=20)
        raw=[f.result() for f in futures]
    begin=min(x['start'] for x in raw)
    ms=1000*(max(x['end'] for x in raw)-begin)
    ttfts=[1000*(x['first']-x['start']) for x in raw]
    stats=[dict(zip(['seq','calls','checks','issued','exact','partial','failed','hit_rows','direct','rank','mode','extra','segments','reject','mixed','multi','steps'],struct.unpack_from('<17Q',page,4096*(i+1)))) for i in range(2)]
    row=dict(tag=j['tag'],arm=arm,rep=rep,ms=ms,ttft=st.median(ttfts),ttfts=ttfts,workers=stats,
         offsets_ms=[1000*(x['start']-begin) for x in raw],desired_ms=[d*1000 for d in delay],
         itl=[t for x in raw for t in x['itl']],digests=[x['digest'] for x in raw],disk0=disk0,disk1=io(D),epoch=time.time())
    with (D/'timings.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    assert all(w['seq']==seq and w['calls'] and w['mode']==modes.index(arm) and w['steps']==w['calls'] and w['direct'] and not w['failed'] and w['rank']==i for i,w in enumerate(stats)),stats
    if check:assert all(w['checks']==w['calls'] for w in stats)
    return row
def plan():
    specs=[(1,1536,'burst',True,8,'doc'),(4,1536,'burst',False,8,'doc'),(4,1792,'waves',False,16,'random'),
           (8,1280,'paced',False,16,'doc'),(4,1664,'poisson',True,16,'doc'),(2,1024,'burst',False,8,'random')]
    for k,arr in enumerate(['burst','waves','paced','poisson']):
        for b,l,eq,n,src in [(8,1792,False,8,'random'),(4,1920,False,32,'doc'),(8,1536,True,16,'doc'),(4,512,True,8,'random')]:
            specs.append((b,l,arr,eq,n,src))
    for b,l,arr in [(2,960,'burst'),(2,1328,'burst'),(2,1680,'paced'),(2,1920,'waves'),(4,1440,'burst'),(8,992,'burst'),(8,1792,'burst'),(8,1920,'waves')]:
        specs.append((b,l,arr,True,16,'random'))
    return [dict(shared=i>=27,tag=f'serve{i:03}',batch=b,length=l,arrival=arr,equal=eq,new=n,source=src,seed=72210+i,pairs=12) for i,(b,l,arr,eq,n,src) in enumerate(specs)]
def main():
    assert not (D/'timings.jsonl').exists()
    if kind=='short':
        jobs=plan()
        for j in jobs:j['pairs']=12
        sm=[dict(jobs[0],tag='smoke1',pairs=1),dict(jobs[1],tag='smoke4',pairs=1)]
    else:
        jobs=[]
        def add(tag,lens,arr,new,seed,ms=None):
            j=dict(tag=tag,batch=len(lens),lens=lens,arrival=arr,new=new,source='random',seed=seed,pairs=18)
            if ms is not None:j['arr_ms']=ms
            jobs.append(j)
        add('long04',[32768]*4,'burst',8,34325)
        add('interleave',[256,24576,512,24576,384,16384,128,12288],'waves',48,9041)
        add('stair',[512,8192,16384,12288,1024,32768,2048,4096],'paced',32,9042)
        add('reorder',[1024,512,1024,8192,32768,16384,24576,6144],'poisson',48,9043)
        add('split',[1536,40960,6144,12288],'custom',64,9044,[0,90,480,800])
        add('decode_first',[384,384,512,768,32768,24576,16384,8192],'custom',96,9045,[0,0,0,0,360,420,850,950])
        add('late_burst',[24576,8192,16384,1024,768,192,256,12288],'custom',32,9046,[0,0,0,250,450,600,700,1120])
        add('mix16',[512,1536,256,12288,4096,8192,384,16384]*2,'poisson',32,9047)
        add('balanced',[12288]*8,'waves',24,9048)
        add('long01',[32768],'burst',8,34322)
        sm=[dict(jobs[-1],tag='smoke32k',pairs=1),dict(jobs[1],tag='smokeMix',pairs=1)]
    for j in jobs+sm:j['sha256']=sha(inputs(j))
    (D/'plan.json').write_text(json.dumps(jobs+sm,indent=1))
    trial_id=0
    for j in sm+jobs:
        ts=inputs(j)
        arms=modes
        orders=list(itertools.permutations(arms))
        print('START',kind,j['tag'],flush=True)
        # Serialize all SSD traffic, including checks, warmups and all three arms.
        # Release at 6-pair boundaries for bounded lock holding.
        for begin in range(0,j['pairs'],6):
            with exclusive(kind+'_'+j['tag']+'_'+str(begin)):
                for rep in range(-3 if not begin else begin,min(begin+6,j['pairs'])):
                    ok=quiet()
                    group={}
                    for arm in (arms if rep<0 else orders[rep%len(orders)]):
                        trial_id+=1
                        row=trial(j,ts,arm,rep,trial_id)
                        group[arm]=row
                    if rep==-3:
                        print('CHECK',j['tag'],[x['workers'][0] for x in group.values()],flush=True)
                        if j['tag'] in ('smoke1','smoke32k'):
                            assert all(w['exact']>0 for a in arms[1:] for w in group[a]['workers'])
                    if kind=='short' and j['batch']==1:assert all(x['digests']==group['pr']['digests'] for x in group.values())
                    residual=sum(max(0,x['disk1'][1]-x['disk0'][1]-(x['disk1'][4]-x['disk0'][4])) for x in group.values())
                    record(D/'io.jsonl',dict(tag=j['tag'],rep=rep,quiet=ok,extra_read=residual,clean=ok and residual<8*1024**2))
                    (D/'progress').write_text(json.dumps([j['tag'],rep]))
            time.sleep(.1)
        (D/(j['tag']+'.ok')).touch()
        print('PASS',kind,j['tag'],flush=True)
    (D/'complete').touch()
if __name__=='__main__':main()
