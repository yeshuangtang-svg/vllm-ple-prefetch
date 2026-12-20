"""Bounded raw BF16 (int16 view) host-row replay for one active sequence in one trusted session.
The caller supplies *actual* prompt positions from vLLM's scheduler. No KV
state is stored here. Scope to one model instance and invalidate on any reload.
"""
import numpy as np
from time import perf_counter

def ms(t):return 1000*(perf_counter()-t)
class TailCache:
    def __init__(self,capacity=2112,block=2112,strategy='end',shift=True):
        if not 0<capacity<=131072 or block<1:raise ValueError('invalid retention size')
        if strategy not in {'end','boundary','start'}:raise ValueError('strategy')
        self.capacity,self.block,self.strategy,self.shift=capacity,block,strategy,shift
        self.keys=np.empty((2,capacity,16),np.int64)
        self.values=np.empty((2,capacity,16,128),np.int16)
        self.bytes=self.keys.nbytes+self.values.nbytes
        self.reset()
    def reset(self):
        self.slot=0
        self.start=self.stop=self.previous=0
        self.owner=None
        self.opened=False
    def begin(self,owner,total,skipped):
        if self.opened:raise RuntimeError('a request is already using this session')
        if not 0<=skipped<total:raise ValueError('prompt bounds')
        if self.owner is not owner:self.reset()
        self.owner=owner
        self.total=total
        self.at=skipped
        first={'start':0,'end':max(total-self.capacity,0),
               'boundary':((total-1)//self.block)*self.block}[self.strategy]
        self.lo=max(first,skipped)
        self.hi=max(self.lo,min(total,first+self.capacity))
        self.opened=True
    def gather(self,x,buf,fetch,z):
        # x contains only live IDs. fetch writes rows beginning at buf[0].
        n=len(x);end=self.at+n
        if not self.opened or not n or end>self.total:raise ValueError('position outside prompt')
        start=perf_counter()
        k=x.numpy()
        dest=buf[:n].view(-1,16,128).numpy()
        if k.shape!=(n,16) or dest.dtype!=np.int16:raise ValueError('unexpected layout')
        hit=None
        if self.start<self.stop:
            for delta in ([0,self.total-self.previous] if self.shift and self.total!=self.previous else [0]):
                a=max(self.at,self.start+delta)
                b=min(end,self.stop+delta)
                if b<=a:continue
                src=slice(a-delta-self.start,b-delta-self.start)
                out=slice(a-self.at,b-self.at)
                if hit is None:hit=np.full(n,-1,np.int32)
                equal=(k[out]==self.keys[self.slot,src]).all(axis=1)
                hit[out][equal]=np.arange(src.start,src.stop,dtype=np.int32)[equal]
        ok=hit>=0 if hit is not None else None
        cnt=int(ok.sum()) if ok is not None else 0
        z['query_ms']+=ms(start)
        start=perf_counter()
        if not cnt:fetch(x)
        elif cnt<n:fetch(x[np.flatnonzero(~ok)])
        z['wait_ms']+=ms(start)
        start=perf_counter()
        if cnt:
            if cnt<n:dest[~ok]=dest[:n-cnt].copy()
            if cnt==n and hit[-1]-hit[0]==n-1 and (np.diff(hit)==1).all():
                dest[:]=self.values[self.slot,hit[0]:hit[-1]+1]
            else:dest[ok]=self.values[self.slot,hit[ok]]
        z['copy_ms']+=ms(start)
        z['hits']+=cnt*16
        z['submitted']+=(n-cnt)*16
        z['live_rows']+=n*16
        z['lookups']+=1
        a=max(self.at,self.lo)
        b=min(end,self.hi)
        if b>a:
            start=perf_counter()
            src=slice(a-self.at,b-self.at)
            dst=slice(a-self.lo,b-self.lo)
            self.keys[1-self.slot,dst]=k[src]
            self.values[1-self.slot,dst]=dest[src]
            z['inserted']+=16*(b-a)
            z['admit_ms']+=ms(start)
        self.at=end
    def finish(self,z,ok=True):
        if not self.opened:return
        self.opened=False
        if ok:
            if self.at!=self.total:raise ValueError('partial prefill')
            start=perf_counter()
            z['evictions']+=(self.stop-self.start)*16
            self.slot=1-self.slot
            self.start=self.lo;self.stop=self.hi;self.previous=self.total
            z['evict_ms']+=ms(start)
