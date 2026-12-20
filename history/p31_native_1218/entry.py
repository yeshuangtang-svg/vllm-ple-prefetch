import fcntl,sys,os,shutil,time,json,traceback,subprocess as sp
from pathlib import Path as P
D=P.cwd()
U=D.parent
def audit(arm):
    pkg=D/('audit_'+arm)/'vllm'
    shutil.copytree(D/arm/'vllm',pkg,symlinks=True)
    def edit(path,fn):
        f=pkg/path
        assert not f.is_symlink() and f.resolve().is_relative_to(pkg.resolve())
        text=fn(f.read_text())
        compile(text,str(f),'exec')
        f.write_text(text)
    def intercept(s):
        anchor='        if self.masked_token_ids is not None:\n            logits.index_fill_'
        assert s.count(anchor)==1
        return s.replace(anchor,'        from probe31 import capture\n        capture(logits, global_input_batch)\n'+anchor)
    edit('v1/worker/gpu/model_runner.py',intercept)
    edit('models/qwen4_exp/nvidia/ngram_embedding.py',
         lambda s:s+'\nfrom probe31 import attach\nattach(Qwen4ExpPLEDiskOffloadEmbedding)\n')

def execute(label,tree,args,root=None,limit=5400):
    env=os.environ.copy()
    env.update(PYTHONPATH=str(D/tree)+':'+env['PYTHONPATH'])
    if root:
        root.mkdir(parents=True)
        control=root/'control'
        control.write_bytes(bytes(16384))
        env.update(PLE_PAGE=str(control),VLLM_ENABLE_V1_MULTIPROCESSING='0')
    print('START',label,time.strftime('%F %T'),flush=True)
    with open(label+'.log','x') as log:
        rc=sp.run([sys.executable,'-u',*args],env=env,stdout=log,stderr=sp.STDOUT,timeout=limit).returncode
    with open('status.jsonl','a') as out:print(json.dumps(dict(label=label,rc=rc,end=time.time())),file=out)
    print('END',label,rc,flush=True)
    if rc:print((D/(label+'.log')).read_text(errors='replace')[-1300:],flush=True)
    return rc

def main():
    assert (D/'prepared').exists() and not (D/'status.jsonl').exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'].count(',')==1
    sp.run(['sha256sum','-c','sources.sha256'],check=True)
    if execute('fixtures','native',['cases31.py']):raise RuntimeError('fixture integrity')
    rc=execute('pytest','native',['-m','pytest','--noconftest','-q',
        'native/tests/models/qwen4_exp/test_ple.py','native/tests/models/qwen4_exp/test_ple_disk_reader.py',
        '-k','overlap or predicts_next or disk_offload or predicted_spans or disk_reader or request_spans'])
    if rc:raise RuntimeError('unit regression')
    for arm in ['pr','p28','native']:audit(arm)
    failed=[]
    with open(U/'accept_p28_1217/nvme2n1.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for kind in ('long','short'):
            ok=True
            for arm in ('pr','native','p28'):
                label=kind+'_'+arm
                rc=execute(label,'audit_'+arm,['verify31.py',kind,arm],D/'results'/kind/arm)
                if rc:
                    failed.append(label);ok=False
                time.sleep(6)
            if ok and execute(kind+'_compare','native',['compare31.py',kind]):failed.append(kind+'_compare')
        for kind in ('short','long'):
            label='http_'+kind
            if execute(label,'native',['http31.py',kind]):failed.append(label)
            time.sleep(6)
    (D/'verdict.json').write_text(json.dumps(dict(failed=failed,passed=not failed)))
    if failed:raise RuntimeError(failed)
    print('REGRESSION_COMPLETE',flush=True)
if __name__=='__main__':main()
