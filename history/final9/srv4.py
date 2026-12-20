"""Real HTTP regression of the merged source tree without audit patches."""
import sys,os,time,json,subprocess as sp,shutil,socket,signal,urllib.request
from pathlib import Path as P
U=P(os.environ['U'])
D=P.cwd()
from cases31 import plan, fixed, delays
import threading,hashlib
from concurrent.futures import ThreadPoolExecutor
clock=time.perf_counter
from conf import config,tree
from private_io import target,cold,files
import statistics as st, fcntl,random
def server(kind,arm):
    T.mkdir()
    assert not (T/'timings.jsonl').exists()

    env=os.environ.copy()
    large=kind=='long'
    cfg=config(kind,arm)
    env["PYTHONPATH"]=str(tree(arm))+":"+env["PYTHONPATH"]
    (T/'source').write_text(str(tree(arm)))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    url='http://127.0.0.1:'+str(port)
    args=[sys.executable,'-m','vllm.entrypoints.cli.main','serve',str(target),'--host','127.0.0.1','--port',str(port),
     '--served-model-name','plelab','--trust-remote-code','--tensor-parallel-size','2','--distributed-executor-backend','mp',
     '--dtype','bfloat16','--kv-cache-dtype','bfloat16','--disable-prefix-caching','--no-async-scheduling',
     '--attention-config',json.dumps(cfg['attention_config']),'--long-prefill-token-threshold','512','--max-num-batched-tokens','1024',
     '--max-num-seqs','16','--max-model-len','9216','--enable-chunked-prefill','--gpu-memory-utilization','0.69',
     '--seed','42','--engram-config',json.dumps(cfg['engram_config']),'--num-gpu-blocks-override','1200',
     '--compilation-config',json.dumps(dict(cfg['compilation_config'],cudagraph_capture_sizes=[128,512,1024],max_cudagraph_capture_size=1024))]
    if large:
        args[args.index('--max-model-len')+1]='131104'
        args[args.index('--long-prefill-token-threshold')+1]='0'
        args[args.index('--max-num-batched-tokens')+1]='8192'
        args[args.index('--gpu-memory-utilization')+1]='0.82'
        i=args.index('--num-gpu-blocks-override')
        del args[i:i+2]
        args[-1]=json.dumps(dict(cfg['compilation_config'],cudagraph_capture_sizes=[128,512,1024,2048,4096,8192],max_cudagraph_capture_size=8192))
    if arm not in ('B','Bdirect') and os.getenv('PLE_GDN','triton')=='triton':args+=['--additional-config',json.dumps(dict(gdn_prefill_backend='triton'))]
    (T/'command.json').write_text(json.dumps(args))
    (T/'url').write_text(url)
    with (T/'serve.log').open('x') as log:p=sp.Popen(args,env=env,stdout=log,stderr=sp.STDOUT)
    try:
        for _ in range(480):
            if p.poll() is not None:raise RuntimeError('server exited '+str(p.returncode))
            try:
                with urllib.request.urlopen(url+'/health',timeout=2) as r:
                    if r.status==200:break
            except Exception:pass
            time.sleep(2)
        else:raise TimeoutError('readiness')
        print('HEALTH_READY',url,flush=True)
    except BaseException:
        if p.poll() is None:p.terminate()
        raise
    return p,url
def sha(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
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
    return dict(start=started,first=times[0],last=times[-1],end=clock(),digest=sha(ids),output=ids,itl=[1000*(b-a) for a,b in zip(times,times[1:])])


def sample():
    vals=[int(x) for x in P('/sys/class/block/nvme2n1/stat').read_text().split()]
    worker_read=[]
    for pid in pids:
        row=(P('/proc')/str(pid)/'io').read_text().splitlines()
        worker_read.append(int(next(x for x in row if x.startswith('read_bytes:')).split()[1]))
    return [time.time(),vals[2]*512,vals[6]*512,sum(worker_read)]
def workers(pid):
    # Collect only descendants with a PLE shard fd, never inspect unrelated processes.
    import psutil
    paths={str(x.resolve()) for x in target.glob("*.safetensors")}
    out=[]
    for x in psutil.Process(pid).children(recursive=True):
        try:
            fs=[f for f in x.open_files() if f.path in paths and P(f.path).name in files and bool(f.flags & os.O_DIRECT)==(arm not in ("A","F"))]
            if fs:
                with (T/'direct.jsonl').open('a') as f:print(json.dumps(dict(pid=x.pid,files=sorted(set(P(item.path).name for item in fs)),flags=[item.flags for item in fs])),file=f)
                out.append(x.pid)
        except psutil.NoSuchProcess:pass
    return sorted(out)
def trial(j,rep,state):
    ts,h,_=fixed(j)
    offsets=delays(j)
    gate=threading.Barrier(len(ts)+1)
    residency=cold() if state=="cold" else None
    if residency:assert residency[0]/residency[1]<.015,residency
    with ThreadPoolExecutor(len(ts)) as pool:
        start=clock()+.04
        futures=[pool.submit(send,t,j['new'],gate,d,start) for t,d in zip(ts,offsets)]
        io0=sample()
        gate.wait(timeout=20)
        rows=[f.result() for f in futures]
        io1=sample()
    t=min(x['start'] for x in rows)
    tt=[1000*(x['first']-x['start']) for x in rows]
    ms=1000*(max(x['end'] for x in rows)-t)
    extra=io1[1]-io0[1]-(io1[-1]-io0[-1])
    obj=dict(tag=j['tag'],input=h,arm=arm,rep=rep,cache=state,resident=residency,responses=rows,io0=io0,io1=io1,
             extra=extra,read=io1[-1]-io0[-1],ttfts=tt,ttft=st.median(tt),ms=ms,tokens=sum(map(len,ts)),offsets=offsets)
    with (T/'timings.jsonl').open('a') as f:print(json.dumps(obj),file=f)
    print('PASS',kind,arm,j['tag'],rep,state,round(ms,1),round(obj['ttft'],1),round(obj['read']/2**20,1),flush=True)
def run():
    global pids,url
    p,url=server(kind,arm)
    try:
        pids=workers(p.pid)
        print('WORKERS',pids,flush=True)
        assert len(pids)==2
        wanted=('long01','reorder') if kind=='long' else ('serve000','serve001','serve006','serve010','serve015','serve020','serve029')
        cases=[j for j in plan(kind) if j['tag'] in wanted]
        assert len(cases)==len(wanted)
        for j in cases:
            with open(U/'accept_p28_1217/nvme2n1.lock','a') as lk:
                fcntl.flock(lk,fcntl.LOCK_EX)
                for rep in range(-2,n):
                    if arm=='Bdirect':trial(j,rep,'direct')
                    else:
                        trial(j,rep,'cold')
                        trial(j,rep,'warm')
        (T/'complete').touch()
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=70)
            except sp.TimeoutExpired:p.kill();p.wait()
if __name__=='__main__':
    kind,label,N,*arms=sys.argv[1:]
    n=int(N)
    assert n>=1 and (D/'private.json').exists()
    for arm in arms:
        T=D/(label+'_'+arm)
        print('START',kind,T,time.strftime('%F %T'),flush=True)
        run()
        time.sleep(5)
    print('SERVING_FINISHED',flush=True)
