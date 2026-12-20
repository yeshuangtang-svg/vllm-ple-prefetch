"""Isolated CPU regression for request-order copies and tiny-chunk fallback."""
from __future__ import annotations
import ast,logging,torch,random
from pathlib import Path
from concurrent.futures import Future,ThreadPoolExecutor
from typing import NamedTuple
logger=logging.getLogger(__name__)
pool=ThreadPoolExecutor(1)
def _overlap_executor():return pool
def methods(path):
    tree=ast.parse(Path(path).read_text())
    for node in tree.body:
        if not isinstance(node,ast.ClassDef):continue
        if node.name=='_PrefetchedRows':
            exec(compile(ast.unparse(node),path,'exec'),globals())
        if node.name=='Qwen4ExpPLEDiskOffloadEmbedding':
            node.bases=[]
            node.body=[v for v in node.body if isinstance(v,ast.FunctionDef) and v.name in ('_distinct_ids','_gather_host_rows','_take_next_read','_copy_predicted_rows','start_next_read')]
            exec(compile(ast.unparse(node),path,'exec'),globals())
            return globals()[node.name]
def test(path,guard):
    cls=methods(path)
    ncase=0
    for n in (1,2,32,63,64,65,128,512):
        prediction=torch.arange(n*2).view(n,2)%16
        extra=torch.tensor([[20,21]])
        for live in [prediction,torch.cat([prediction,extra]),torch.cat([extra,prediction]),prediction.flip(0),prediction[:max(1,n-1)],prediction[-max(1,n-1):],extra]:
            obj=cls()
            obj._planes={}
            obj._next_rows={}
            obj._distinct_rows={}
            tables={}
            obj._overlap=True
            obj._fds={1:True}
            obj._next_read=None
            obj.org_vocab_size=obj._shard_size=32
            obj._next_ids=prediction.clone()
            for name,w in [('weight',8),('weight_scale',2)]:
                tables[name]=torch.arange(32*w).view(32,w).byte()
                obj._planes[name]=(None,torch.full((514,2,w),255,dtype=torch.uint8))
                obj._next_rows[name]=torch.empty((1028,w),dtype=torch.uint8)
                obj._distinct_rows[name]=torch.empty_like(obj._next_rows[name])
            def read(name,sh,loc,rows):rows.copy_(tables[name][loc])
            obj._read_rows=read
            obj.start_next_read(n)
            obj._next_ids.zero_()
            pred=obj._next_read.result()
            assert bool(pred.packed)==(not guard or n>=64)
            obj._gather_host_rows(live)
            for name,(_,host) in obj._planes.items():
                assert torch.equal(host[:len(live)],tables[name][live])
                assert host[len(live):].eq(255).all()
            ncase+=1
    print(path,ncase,'passed')
test('serve_short/vllm/models/qwen4_exp/nvidia/ngram_embedding.py',False)
test('short/guarded.py',True)
pool.shutdown()
