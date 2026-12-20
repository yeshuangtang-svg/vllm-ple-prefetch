import sys,os,time,json,subprocess as sp,shutil,socket,signal,urllib.request
from pathlib import Path as P
U=P(os.environ['U'])
D=P.cwd()
kind=os.environ['PLE_KIND']
T=D/kind
T.mkdir(exist_ok=True)
def server():
    root=D/('serve_'+kind)
    pkg=root/'vllm'
    src=D/'impl' if kind=='p28' else U/'upstream'
    if not pkg.exists():shutil.copytree(src/'vllm',pkg,symlinks=True)
    def modify(name,fn,cls):
        f=pkg/name
        assert f.resolve().is_relative_to(pkg.resolve())
        f.write_text((src/'vllm'/name).read_text()+f'\nfrom hooks import {fn} as _attach_trial\n_attach_trial({cls})\n')
    if kind=='p28':
        modify('models/qwen4_exp/nvidia/ngram_embedding.py','disk','Qwen4ExpPLEDiskOffloadEmbedding')
    else:
        modify('v1/worker/gpu/states.py','requests','RequestState')
        modify('models/qwen4_exp/nvidia/model_state.py','policy','Qwen4ExpModelState')
    env=os.environ.copy()
    env['PYTHONPATH']=str(root)+':'+env['PYTHONPATH']
    control=T/'control'
    control.write_bytes(bytes(16384))
    env['PLE_PAGE']=str(control)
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
        for _ in range(600):
            if (D/'bench.py').exists():break
            time.sleep(1)
        else:raise TimeoutError('client')
        sp.run([sys.executable,'-u','bench.py',url],check=True)
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=70)
            except sp.TimeoutExpired:p.kill();p.wait()
if __name__=='__main__':server()
