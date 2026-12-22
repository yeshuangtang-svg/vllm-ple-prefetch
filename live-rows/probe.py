import os, inspect, json
import torch
from tests.models.qwen4_exp.test_ple import _save_ple_checkpoint, _make_ple_from_checkpoint, stage_host_rows

def test_checkpoint_probe(tmp_path, monkeypatch):
    p=tmp_path/'toy.safetensors'
    _save_ple_checkpoint(p,'bf16')
    m=_make_ple_from_checkpoint(monkeypatch,p,'bf16',disk_offload=True)
    e=m.ngram_embedding
    ids=torch.tensor([31,19,6,49,17,43,24,51],dtype=torch.int32)
    offsets=torch.tensor([0,2,3],dtype=torch.int32)
    ctx=torch.tensor([[3],[0]],dtype=torch.int32)
    table=m.compute_ngram_ids(ids,offsets,ctx)
    old=os.preadv
    reads=[]
    def record(fd,buf,offset,*args):
        reads.append(offset)
        return old(fd,buf,offset,*args)
    monkeypatch.setattr(os,'preadv',record)
    trimmed='num_valid_tokens' in inspect.signature(stage_host_rows).parameters
    kw=dict(num_valid_tokens=3) if trimmed else {}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True) as prof:
        stage_host_rows([(m,e)],ids,offsets,ctx,**kw)
    shapes=[a.input_shapes[0] for a in prof.events() if a.name=='aten::copy_' and len(a.input_shapes[0])==3]
    print('IO_PROBE',trimmed,'num_reads',len(reads),'unique_live',table[:3].unique().numel(),'all',table.unique().numel(),'copy_shapes',shapes)
    assert len(reads)==table[:3].unique().numel()
    assert [3,2,32] in shapes and [8,2,32] not in shapes
    assert not e.staged_rows(8)[3:].count_nonzero()
