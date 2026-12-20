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
    with open(D/'nvme2n1.lock','a') as fd:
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
    # The fallback keeps the unique-row lookup but avoids allocating an
    # ordered copy for tiny residual predictions.
    g=raw.replace('        expected = prediction.ids','        if not prediction.packed:\n            return slice(None)\n        expected = prediction.ids').replace('                # Keep the sorted rows','                if num_tokens < 64:\n                    continue\n                # Keep the sorted rows')
    assert 'if num_tokens < 64:' in g
    (root/'guarded.py').write_text(g)
    (root/'control').write_bytes(bytes(16384))
    os.environ.update(TASK=kind,PLE_PAGE=str(root/'control'),PLE_GUARD=str(root/'guarded.py'),PYTHONPATH=str(pkg.parent)+':'+os.environ['PYTHONPATH'])
    if kind=='fixed':
        name='v1/worker/gpu/model_runner.py'
        s=(src/name).read_text()
        key='        if self.masked_token_ids is not None:\n            logits.index_fill_'
        assert s.count(key)==1
        s=s.replace(key,'        from trace28 import capture\n        capture(logits, global_input_batch)\n'+key)
        assert (pkg/name).resolve().is_relative_to(pkg.resolve())
        (pkg/name).write_text(s)
        os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
