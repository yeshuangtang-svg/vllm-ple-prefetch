import os,errno,torch,pytest
from tests.models.qwen4_exp.test_ple import _save_ple_checkpoint,_make_ple_from_checkpoint
from vllm.models.qwen4_exp.nvidia import flashple_direct as fd

def create(mp,p):
    return _make_ple_from_checkpoint(mp,p,'bf16',disk_offload=True,disk_prefetch='packed').ngram_embedding
def get(e,x):
    e.copy_ids_to_host(x)
    e.stage_rows(len(x))
    return e.staged_rows(len(x)).clone()

@pytest.mark.parametrize('fault', ['no_direct','no_lib','aio_eio','resource','partial','hard','prefetch','invalid','trunc','retry','concurrent'])
def test_real_read(monkeypatch,tmp_path,fault):
    p=tmp_path/'model.safetensors'
    _save_ple_checkpoint(p,'bf16')
    ids=torch.tensor([[0,23],[4,5],[0,23],[8,10]])
    monkeypatch.setenv('FLASHPLE_DIRECT','0')
    ref=get(create(monkeypatch,p),ids)
    monkeypatch.setenv('FLASHPLE_DIRECT','1')
    called=[]
    if fault=='no_direct':
        op=os.open
        def deny(path,flags,*a,**kw):
            if flags&os.O_DIRECT:
                called.append(1)
                raise OSError(errno.EOPNOTSUPP,'unsupported')
            return op(path,flags,*a,**kw)
        monkeypatch.setattr(os,'open',deny)
    e=create(monkeypatch,p)
    assert e._direct==(fault!='no_direct')
    def fail(*a):
        called.append(1)
        if fault=='partial':a[-1].fill_(255)
        raise OSError(errno.EAGAIN if fault=='resource' else errno.EIO,'simulated')
    if fault=='no_lib':
        monkeypatch.setattr(fd,'_reader',fail)
    if fault in ['aio_eio','resource','partial','hard','prefetch']:monkeypatch.setattr(fd,'direct_read',fail)
    if fault=='hard':
        monkeypatch.setattr(os,'preadv',fail)
        with pytest.raises(OSError):get(e,ids)
        assert len(called)>=2
        return
    if fault=='invalid':
        with pytest.raises(IndexError):get(e,torch.tensor([[0,24]]))
        assert e._direct
        return
    if fault in ('retry','trunc'):
        os.truncate(p,p.stat().st_size-4)
        if fault=='trunc':
            with pytest.raises(ValueError,match="truncated"):get(e,ids)
            return
        q=e.prefetch
        q.host[:4].copy_(ids)
        q.submit(e,4,{})
        with pytest.raises(ValueError):q.pending.result(timeout=10)
        assert torch.equal(get(e,ids[1:2]),ref[1:2])
        return
    if fault=='prefetch':
        q=e.prefetch
        q.host[:4].copy_(ids)
        q.submit(e,4,{})
        q.pending.result(timeout=10)
    if fault=='concurrent':
        from concurrent.futures import ThreadPoolExecutor
        es=[create(monkeypatch,p) for _ in range(4)]
        with ThreadPoolExecutor(4) as pool:
            def run(i):
                for j in range(40):
                    assert torch.equal(get(es[i],ids.roll(j,0)),ref.roll(j,0))
            list(pool.map(run,range(4)))
        return
    for i in range(3):
        assert torch.equal(get(e,ids),ref)
    assert len(called)==1 and not e._direct
