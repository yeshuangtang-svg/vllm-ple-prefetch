import os,fcntl,json,time,contextlib,shutil
from pathlib import Path as P
D=P.cwd()
U=D.parent
def sample():
    t=list(map(int,P('/sys/class/block/nvme2n1/stat').read_text().split()))
    return [time.time(),t[2]*512,t[6]*512,t[9]]
def record(file,row):
    with open(file,'a') as f:f.write(json.dumps(row)+'\n')
@contextlib.contextmanager
def exclusive(label):
    with open(U/'accept_p28_1217/nvme2n1.lock','a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        record('locks.jsonl',[label,'begin',os.getpid(),sample()])
        try:yield
        finally:record('locks.jsonl',[label,'end',os.getpid(),sample()])
def quiet():
    for i in range(46):
        a=sample();time.sleep(.25);b=sample()
        if b[1]-a[1]+b[2]-a[2]<1024*1024 and b[3]-a[3]<20:return True
    return False
def io(root):
    read=0
    for i in range(2):
        pid=int((root/f'worker{i}').read_text())
        read+=int([x for x in P(f'/proc/{pid}/io').read_text().splitlines() if x.startswith('read_bytes:')][0].split()[1])
    return sample()+[read]
def setup(kind):
    root=D/kind
    root.mkdir(exist_ok=True)
    pkg=D/('serve_'+kind)/'vllm'
    src=U/'native_3233/impl/vllm'
    if not pkg.exists():shutil.copytree(src,pkg,symlinks=True)
    path='models/qwen4_exp/nvidia/ngram_embedding.py'
    raw=(src/path).read_text()
    assert 'class _PrefetchedRows' in raw
    f=pkg/path
    assert f.resolve().is_relative_to(pkg.resolve())
    f.write_text(raw+'\nfrom hooks import disk as _install_ple\n_install_ple(Qwen4ExpPLEDiskOffloadEmbedding)\n')

    rel='models/qwen4_exp/nvidia/model_state.py'
    old=(src/rel).read_text()
    needle='            next_chunk = ('
    assert old.count(needle)==1
    m=pkg/rel
    assert m.resolve().is_relative_to(pkg.resolve()) and not m.is_symlink()
    m.write_text(old.replace(needle,'            from spans31 import mark\n            mark(self.host_staged_modules, input_batch)\n'+needle))
    (root/'control').write_bytes(bytes(16384))
    os.environ.update(TASK=kind,PLE_PAGE=str(root/'control'),PYTHONPATH=str(pkg.parent)+':'+os.environ['PYTHONPATH'])
