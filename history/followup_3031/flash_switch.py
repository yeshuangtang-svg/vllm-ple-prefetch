"""Experiment-only dispatch; control page is local to this TP engine."""
import os,struct,mmap
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
from lab2729.single import OneStep
FMT='<10Q'
def install(cls):
    old=cls.__init__
    def create(self,*a,**kw):
        old(self,*a,**kw)
        if not self._overlap or self._dummy:return
        assert set(self._planes)=={'weight'} and self._planes['weight'][1].dtype==torch.bfloat16
        path=Path(os.environ['PLE_PAGE'])
        with path.open('r+b') as f:page=mmap.mmap(f.fileno(),0)
        rank=torch.distributed.get_rank()
        assert rank in (0,1)
        pos=4096*(rank+1)
        orig=self._gather_host_rows
        prev=self.start_next_read
        st={'e':self,'orig':orig,'pool':ThreadPoolExecutor(1)}
        approaches=[None,OneStep(st,'ordered'),OneStep(st,'partial')]
        state=[-1,None,0,0]
        def gather(ids):
            seq=struct.unpack_from('<Q',page,0)[0]
            if seq!=state[0]:
                if state[1]:state[1].flush()
                self._take_next_read()
                arm=approaches[seq%4]
                if arm:
                    for key in arm.stats:arm.stats[key]=0
                state[:]=[seq,arm,0,0]
            arm=state[1]
            if arm:arm.gather(ids)
            else:orig(ids)
            state[2]+=1
            if seq & 4:
                distinct,inv,sh,loc=self._distinct_ids(ids.flatten())
                tmp=torch.empty((len(distinct),256),dtype=torch.uint8)
                self._read_rows('weight',sh,loc,tmp)
                buf=self._planes['weight'][1][:len(ids)].view(torch.uint8).reshape(-1,256)
                if not torch.equal(tmp[inv],buf):raise RuntimeError("independent BF16 PLE mismatch")
                state[3]+=1
            stat=arm.stats if arm else {}
            struct.pack_into(FMT,page,pos,seq,state[2],state[3],stat.get('issued',0),stat.get('exact',0),stat.get('partial',0),
                stat.get('failed',0),stat.get('hit_rows',0),int(bool(self._direct_fds)),rank)
        def start(n):
            arm=state[1]
            return arm.start(n) if arm else prev(n)
        self._gather_host_rows=gather
        self.start_next_read=start
        print('PLE_SWITCH_READY',rank,flush=True)
    cls.__init__=create
