"""Bench instrumentation only. None of these hooks are included in p28.patch."""
import hashlib,collections,json,time,threading
import os,struct,mmap,importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch

def shared():
    with open(os.environ['PLE_PAGE'],'r+b') as f:
        return mmap.mmap(f.fileno(),0)

class Audit:
    def __init__(self,e):
        self.e=e
        assert e._overlap and set(e._planes)=={'weight'}
        assert e._planes['weight'][1].dtype==torch.bfloat16
        self.page=shared()
        self.rank=torch.distributed.get_rank()
        self.reset(-1)
    def reset(self,seq):
        self.seq=seq
        self.calls=self.checks=self.issued=self.exact=self.partial=self.failed=self.hits=0
        self.mode=self.extra=self.segments=self.reject=0
    def current(self):
        return struct.unpack_from('<Q',self.page)[0]
    def finish(self,x):
        self.calls+=1
        if self.seq & 4:
            e=self.e
            k,inv,sh,loc=e._distinct_ids(x.flatten())
            buf=torch.empty((len(k),256),dtype=torch.uint8)
            e._read_rows('weight',sh,loc,buf)
            live=e._planes['weight'][1][:len(x)].view(torch.uint8).reshape(-1,256)
            if not torch.equal(live,buf[inv]):raise RuntimeError('BF16 PLE row mismatch')
            self.checks+=1
        struct.pack_into('<17Q',self.page,4096*(self.rank+1),self.seq,self.calls,self.checks,
            self.issued,self.exact,self.partial,self.failed,self.hits,int(bool(self.e._direct_fds)),self.rank,self.mode,self.extra,self.segments,self.reject,getattr(self,"mixed",0),getattr(self,"multi",0),getattr(self,"steps",0))

def disk(cls):
    name=cls.__module__.rsplit('.',1)[0]+'.pr_reference'
    src=Path(os.environ['U'])/'upstream/vllm/models/qwen4_exp/nvidia/ngram_embedding.py'
    spec=importlib.util.spec_from_file_location(name,src)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pr=mod.Qwen4ExpPLEDiskOffloadEmbedding
    init=cls.__init__
    from spans31 import gather as gather31
    def create(e,*a,**kw):
        init(e,*a,**kw)
        if e._dummy or not e._overlap:return
        s=Audit(e)
        e._s31=s
        root=Path(os.environ['PLE_PAGE']).parent
        (root/f'worker{s.rank}').write_text(str(os.getpid()))
        def spans(ids,pred):
            remaining=s.arm._copy_predicted_rows(e,ids,pred)
            if remaining!=slice(None):
                if len(ids)==len(pred.ids):s.exact+=1
                else:s.partial+=1
                s.hits+=min(ids.numel(),pred.ids.numel())
            return remaining
        e._copy_predicted_rows=spans
        def gather(ids):
            seq=s.current()
            if seq!=s.seq:
                e._take_next_read()
                s.reset(seq)
                s.mode=seq%4
                s.arm=[pr,cls,cls][s.mode]
                e._take_next_read=s.arm._take_next_read.__get__(e)
            if s.mode==2:
                gather31(e,ids,s)
            else:
                s.arm._gather_host_rows(e,ids)
            s.finish(ids)
        def start(n):
            if n:s.issued+=1
            return s.arm.start_next_read(e,n)
        e._gather_host_rows=gather
        e.start_next_read=start
        print('DISK_NATIVE',s.rank,src,cls.__module__,flush=True)
    cls.__init__=create
