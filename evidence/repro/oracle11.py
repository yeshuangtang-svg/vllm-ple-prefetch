"""CPU oracle. Use the real planner consumer with synthetic 2-plane storage."""
import random, json, torch
from collections import Counter
from vllm.models.qwen4_exp.nvidia.ple_prefetch import DiskPrefetch
torch.set_num_threads(1)
torch.manual_seed(728)
rng=random.Random(28)
class Table:
    org_vocab_size=311
    _shard_size=104
    def __init__(self,heads):
        self._host_ids=torch.empty(65,heads,dtype=torch.long)
        self._planes={}
        self._distinct_rows={}
        self.source={}
        for k,width in (('data',48),('scale',3)):
            host=torch.full((65,heads,width),207,dtype=torch.uint8)
            self._planes[k]=(None,host)
            self._distinct_rows[k]=torch.empty(65*heads,width,dtype=torch.uint8)
            self.source[k]=torch.randint(256,(311,width),dtype=torch.uint8)
    def _read_rows(self,name,shard,local,out):
        out.copy_(self.source[name][shard*self._shard_size+local])
@torch.inference_mode()
def check():
    counts=Counter()
    for mode in ('async','packed'):
        for heads in (1,2,5,8):
            t=Table(heads)
            job=DiskPrefetch(t,mode=='packed')
            for case in range(512):
                kind=case%8
                m,n=rng.randint(2,32),rng.randint(1,32)
                def draw(length):return torch.randint(0,311,(length,heads))
                x=draw(m)
                y=(x,x[:m-1],x[1:],torch.cat([x,draw(n)]),torch.cat([draw(n),x]),x.flip(0),draw(n),x[:1].repeat(n,1))[kind]
                if case%11==0:
                    x=x%9
                    y=y%9
                if case%19==0:
                    job.host[:m].copy_(draw(m))
                    job.submit(t,m)
                    counts['abandoned']+=1
                job.host[:m].copy_(x)
                job.submit(t,m)
                job.host.fill_(-1)
                for _,host in t._planes.values():host.fill_(207)
                assert job.consume(t,y)
                assert job.pending is None
                for k,(_,host) in t._planes.items():
                    assert torch.equal(host[:len(y)],t.source[k][y]),(mode,heads,case)
                    assert (host[len(y):]==207).all()
                counts[mode]+=1
                counts['live_positions']+=y.numel()
    print(json.dumps(dict(counts),sort_keys=True))
check()
