"""Bench instrumentation only. None of these hooks are included in p28.patch."""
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
    src=Path(os.environ['U'])/'upstream/vllm/models/qwen4_exp/nvidia/ngram_embedding.py'
    spec=importlib.util.spec_from_file_location(name,src)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pr=mod.Qwen4ExpPLEDiskOffloadEmbedding
    init=cls.__init__
    def create(e,*a,**kw):
        init(e,*a,**kw)
        if e._dummy or not e._overlap:return
        s=Audit(e)
        def spans(ids,pred):
            remaining=cls._copy_predicted_rows(e,ids,pred)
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
                s.arm=cls if s.mode else pr
                e._take_next_read=s.arm._take_next_read.__get__(e)
            s.arm._gather_host_rows(e,ids)
            s.finish(ids)
        def start(n):
            if n:s.issued+=1
            return s.arm.start_next_read(e,n)
        e._gather_host_rows=gather
        e.start_next_read=start
        print('DISK_NATIVE',s.rank,src,cls.__module__,flush=True)
    cls.__init__=create

def requests(cls):
    add=cls.add_request
    remove=cls.remove_request
    def track(self,req_id,prompt_len,all_token_ids,num_computed_tokens,max_tokens):
        result=add(self,req_id,prompt_len,all_token_ids,num_computed_tokens,max_tokens)
        if not hasattr(self,'_prompts27'):self._prompts27={}
        if not num_computed_tokens and 0<prompt_len<=2048:
            self._prompts27[req_id]=all_token_ids[:prompt_len]
        return result
    def forget(self,req_id):
        getattr(self,'_prompts27',{}).pop(req_id,None)
        return remove(self,req_id)
    cls.add_request=track
    cls.remove_request=forget

def choose2(ts,budget=1024):
    n=sum(map(len,ts))
    if len(ts)<2 or n>16384:return 'pr'
    if len(ts)==2 and min(map(len,ts))>=384 and max(map(len,ts))<=2048:return 'stripe'
    if budget>1024 or n<=budget:return 'pr'
    if len(ts)>4 and all(t[:128]==ts[0][:128] for t in ts):return 'ahead'
    return 'stripe'

def policy(cls):
    orig=cls.prepare_inputs
    def prepare(self,input_batch,req_states):
        if not self.host_staged_modules:return orig(self,input_batch,req_states)
        from lab2729.orig_compare_worker import Window,load_constants
        if not hasattr(self,'audit27'):
            (_,e),=self.host_staged_modules
            assert self.disk_offload_overlap
            self.audit27=s=Audit(e)
            s.pool=ThreadPoolExecutor(1)
            s.constants=load_constants()
            s.w=None
            s.original=e._gather_host_rows
            def audited(x):
                if s.w is None:s.original(x)
                else:
                    s.w.gather(x)
                    s.hits=s.w.hits
                    s.partial=s.w.miss
                    s.exact=s.w.rows
                s.finish(x)
            e._gather_host_rows=audited
            print('SERVE_POLICY_V2',s.rank,flush=True)
        s=self.audit27
        seq=s.current()
        if seq!=s.seq:
            if s.w:s.w.drain()
            s.e._take_next_read()
            s.reset(seq)
            s.w=None
            s.admitted=set()
            s.total=0
            s.disabled=False
            self.disk_offload_overlap=True
        if seq%4==1 and not s.disabled:
            # Only prompts already admitted by the scheduler. A lone first
            # arrival can be joined later while it is still in prefill.
            active={r:t for r,t in getattr(req_states,'_prompts27',{}).items()
                    if r in req_states.req_id_to_index and
                    req_states.num_computed_prefill_tokens[req_states.req_id_to_index[r]]<len(t)}
            cohort=[v for r,v in active.items() if r not in s.admitted]
            if cohort:
                if s.w is None:
                    mode=choose2(cohort)
                    if mode!='pr':
                        s.e._take_next_read()
                        s.w=Window(s.e,dict(mode=mode,chunk=512),s.pool,s.constants)
                        self.disk_offload_overlap=False
                        s.mode=1 if mode=='stripe' else 2
                if s.w:
                    s.total+=sum(map(len,cohort))
                    if s.total<=16384:
                        s.w.admit(cohort)
                        s.admitted.update(active)
                        s.issued+=1
                    else:
                        s.w.drain()
                        s.w=None
                        self.disk_offload_overlap=True
                        s.disabled=True
                        s.mode=3
        return orig(self,input_batch,req_states)
    cls.prepare_inputs=prepare
