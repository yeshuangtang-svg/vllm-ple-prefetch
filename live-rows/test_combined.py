import pytest
import torch
from tests.models.qwen4_exp.test_ple import _save_ple_checkpoint, _make_ple_from_checkpoint, stage_host_rows

@pytest.mark.parametrize('how',['hit','prefix','miss'])
@pytest.mark.parametrize('mode',['packed','async'])
def test_p28_padded_prefill(tmp_path,monkeypatch,mode,how):
    p=tmp_path/'tiny.safetensors'
    _save_ple_checkpoint(p,'bf16')
    m=_make_ple_from_checkpoint(monkeypatch,p,'bf16',disk_offload=True,disk_prefetch=mode)
    e=m.ngram_embedding
    ids=torch.tensor([31,19,6,49,17,43,24,51],dtype=torch.int32)
    offsets=torch.tensor([0,2,3],dtype=torch.int32)
    ctx=torch.tensor([[3],[0]],dtype=torch.int32)
    stage_host_rows([(m,e)],ids,offsets,ctx)
    full=e.staged_rows(8).clone()
    h=m.compute_ngram_ids(ids,offsets,ctx)[:3]
    pred={'hit':h,'prefix':h[:2],'miss':(h+1)%24}[how]
    e.prefetch.host[:len(pred)].copy_(pred)
    e.prefetch.submit(e,len(pred))
    e.prefetch.pending.result(timeout=10)
    stage_host_rows([(m,e)],ids,offsets,ctx,num_valid_tokens=3)
    staged=e.staged_rows(8)
    assert torch.equal(staged[:3],full[:3])
    assert not staged[3:].count_nonzero()
    assert e.prefetch.pending is None
