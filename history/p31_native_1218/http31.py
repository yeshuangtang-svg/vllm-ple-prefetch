"""Real HTTP regression of the merged source tree without audit patches."""
import sys,os,time,json,subprocess as sp,shutil,socket,signal,urllib.request
from pathlib import Path as P
U=P(os.environ['U'])
D=P.cwd()
from cases31 import plan, fixed, delays
import threading,hashlib
from concurrent.futures import ThreadPoolExecutor
clock=time.perf_counter
def server(kind):
    T=D/("http_"+kind)
    T.mkdir()
    assert not (T/'timings.jsonl').exists()
    assert os.environ["PYTHONPATH"].split(":")[0]==str(D/"native")
    env=os.environ.copy()
    large=kind=='long'
    cfg=json.loads((U/'settings.json').read_text())
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    url='http://127.0.0.1:'+str(port)
    args=[sys.executable,'-m','vllm.entrypoints.cli.main','serve',str(U/'model-view'),'--host','127.0.0.1','--port',str(port),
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
    (T/'command.json').write_text(json.dumps(args))
    (T/'url').write_text(url)
    p=sp.Popen(args,env=env)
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
    return dict(start=started,first=times[0],last=times[-1],end=clock(),digest=sha(ids),itl=[1000*(b-a) for a,b in zip(times,times[1:])])

if __name__=='__main__':
    kind=sys.argv[1]
    p,url=server(kind)
    try:
        T=D/('http_'+kind)
        for j in plan(kind):
            ts,h,_=fixed(j)
            offsets=delays(j)
            gate=threading.Barrier(len(ts)+1)
            with ThreadPoolExecutor(len(ts)) as pool:
                start=clock()+.03
                futures=[pool.submit(send,t,j['new'],gate,d,start) for t,d in zip(ts,offsets)]
                gate.wait(timeout=20)
                rows=[f.result() for f in futures]
            with (T/'timings.jsonl').open('a') as f:print(json.dumps(dict(tag=j['tag'],input=h,responses=rows)),file=f)
            print('HTTP_OK',kind,j['tag'],len(rows),flush=True)
        (T/'complete').touch()
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=70)
            except sp.TimeoutExpired:p.kill();p.wait()
