"""Bench instrumentation only. None of these hooks are included in p28.patch."""
import hashlib,collections,json,time,threading,meter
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
        self.mode=0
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
        struct.pack_into('<11Q',self.page,4096*(self.rank+1),self.seq,self.calls,self.checks,
            self.issued,self.exact,self.partial,self.failed,self.hits,int(bool(self.e._direct_fds)),self.rank,self.mode)

def disk(cls):
    name=cls.__module__.rsplit('.',1)[0]+'.pr_reference'
    src=Path('fixed/ref28.py').resolve()
    spec=importlib.util.spec_from_file_location(name,src)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pr=mod.Qwen4ExpPLEDiskOffloadEmbedding
    init=cls.__init__
    def create(e,*a,**kw):
        init(e,*a,**kw)
        if e._dummy or not e._overlap:return
        s=Audit(e)
        root=Path(os.environ['PLE_PAGE']).parent
        (root/f'worker{s.rank}').write_text(str(os.getpid()))
        log=root/f'steps{s.rank}.jsonl'
        def save(obj):
            with log.open('a') as f:f.write(json.dumps([s.seq,*obj])+'\n')
        def digest(t):
            return hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()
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
                s.mode=seq%2
                s.arm=[pr,cls][s.mode]
                e._take_next_read=s.arm._take_next_read.__get__(e)
            meter.seq=seq
            meter.step=s.calls+1
            s.arm._gather_host_rows(e,ids)
            meter.flush(root/f'cpu{s.rank}.jsonl')
            if os.environ.get('TASK')=='fixed' and s.seq&4:
                save(['rows',len(ids),digest(ids),digest(e._planes['weight'][1][:len(ids)])])
            s.finish(ids)
        def start(n):
            if n:s.issued+=1
            value=s.arm.start_next_read(e,n)
            meter.flush(root/f'cpu{s.rank}.jsonl')
            return value
        e._gather_host_rows=gather
        e.start_next_read=start
        print('DISK_NATIVE',s.rank,src,cls.__module__,flush=True)
    cls.__init__=create
