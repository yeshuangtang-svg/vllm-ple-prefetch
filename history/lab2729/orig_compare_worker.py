"""Research-only runner adapter for vLLM PR 66941 at 781b1a7."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json, os, time
import numpy as np
import torch
from safetensors import safe_open
from schedule import read_plan

def load_constants():
    path=Path(os.environ['CHECKPOINT'])
    files=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
    eos=json.loads((path/'config.json').read_text())['text_config']['eos_token_id']
    def get(s):
        key='model.language_model.layers.1.ple.ple_embedding.'+s
        with safe_open(path/files[key],framework='pt') as f:
            return f.get_tensor(key).long().numpy()
    return eos, *map(get,['layer_multipliers','ngram_heads_vocab_sizes','ngram_heads_offsets'])

def ids(t, constants):
    eos,a,b,c=constants
    x=np.asarray(t,np.int64)
    p=np.r_[eos,x[:-1]]
    pp=np.where(p==eos,eos,np.r_[eos,p[:-1]])
    v=x*a[0]^p*a[1]
    return np.concatenate([v[:,None]%b[:8]+c[:8],(v^pp*a[2])[:,None]%b[8:]+c[8:]],axis=1)

class Window:
    def __init__(self, e, params, executor, constants):
        self.e=e
        self.executor=executor
        self.constants=constants
        self.cohorts=[]
        self.pending=[]
        self.p=params
        self.rows=self.hits=self.miss=0
        self.wait=0.
        self.pagesize=8192
    def admit(self, requests):
        e=self.e
        keys,mapping=read_plan([ids(t,self.constants) for t in requests],self.p['chunk'],self.p['mode']=='stripe')
        assert len(keys) and keys[0]>=0 and keys[-1]<e.org_vocab_size
        n=len(keys)
        self.rows+=n
        if self.rows>32768*16: raise ValueError('research window exceeded')
        values=torch.empty((n,256),dtype=torch.uint8)
        ready=[]
        ordered=np.empty_like(keys)
        ordered[mapping]=keys
        def read(i):
            with torch.inference_mode():
                batch=ordered[i:i+self.pagesize]
                order=batch.argsort()
                group=torch.from_numpy(batch[order])
                tmp=torch.empty((len(batch),256),dtype=torch.uint8)
                sh=group//e._shard_size
                e._read_rows('weight',sh,group-sh*e._shard_size,tmp)
                values.numpy()[i+order]=tmp.numpy()
        for pos in range(0,n,self.pagesize):
            ready.append(self.executor.submit(read,pos))
        self.cohorts.append((keys,mapping,values,ready))
        self.pending.extend(ready)
    def drain(self):
        for future in self.pending:future.result()
    def gather(self,x):
        e=self.e
        rows=x.numpy().reshape(-1)
        dst=e._planes['weight'][1][:len(x)].view(torch.uint8).reshape(-1,256).numpy()
        missing=np.arange(len(rows))
        for keys,mapping,values,ready in self.cohorts:
            if not len(missing):break
            match=np.searchsorted(keys,rows[missing]).clip(max=len(keys)-1)
            ok=keys[match]==rows[missing]
            if not ok.any():continue
            index=mapping[match[ok]]
            begin=time.perf_counter()
            # Single producer, so all earlier slices have completed when the last does.
            ready[int(index.max())//self.pagesize].result()
            self.wait+=time.perf_counter()-begin
            dst[missing[ok]]=values.numpy()[index]
            self.hits+=len(index)
            missing=missing[~ok]
        if len(missing):
            self.drain()
            self.miss+=len(missing)
            k,inv,sh,loc=e._distinct_ids(torch.from_numpy(rows[missing]))
            tmp=torch.empty((len(k),256),dtype=torch.uint8)
            e._read_rows('weight',sh,loc,tmp)
            dst[missing]=tmp.numpy()[inv.numpy()]

def call(worker,action,p):
    r=worker.model_runner
    if action=='install':
        from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpPLEDiskOffloadEmbedding as Disk
        e,=[v for v in r.model.modules() if isinstance(v,Disk)]
        if not hasattr(worker,'p25_state'):
            assert e._overlap and r.model_state.disk_offload_overlap
            assert set(e._planes)=={'weight'} and e._planes['weight'][1].dtype==torch.bfloat16
            assert e._direct_fds and e._shard_size>0
            worker.p25_state=dict(e=e,orig=e._gather_host_rows,start=e.start_next_read,
                pool=ThreadPoolExecutor(1),constants=load_constants())
        return [str(e._planes['weight'][1].shape),str(type(r.model_state)),e._reader_threads,bool(e._direct_fds)]
    st=worker.p25_state
    e=st['e']
    if action=='begin':
        e._take_next_read()
        native=p['mode']=='pr'
        st['window']=w=None if native else Window(e,p,st['pool'],st['constants'])
        r.model_state.disk_offload_overlap=native
        e._gather_host_rows=st['orig'] if native else w.gather
        e.start_next_read=st['start']
        st['hashes']=[];st['next']=0
        if p['check']:
            gather=e._gather_host_rows
            def record(x):
                gather(x)
                buf=e._planes['weight'][1][:len(x)].view(torch.uint8).numpy()
                st['hashes'].append(hashlib.sha256(buf).hexdigest())
            def count(nt):
                st['next']+=1
                return st['start'](nt)
            e._gather_host_rows=record
            e.start_next_read=count
        torch.cuda.synchronize()
    elif action=='admit':
        st['window'].admit(p)
    elif action=='end':
        w=st['window']
        try:
            if w:w.drain()
            else:e._take_next_read()
            torch.cuda.synchronize()
            return dict(hashes=st['hashes'],next=st['next'],hits=w.hits if w else 0,
                misses=w.miss if w else 0,submitted=w.rows if w else 0,wait_ms=w.wait*1000 if w else 0)
        finally:
            e._gather_host_rows=st['orig'];e.start_next_read=st['start']
            r.model_state.disk_offload_overlap=True
            st['window']=None
    else:raise ValueError(action)
