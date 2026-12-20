from pathlib import Path
import time,ctypes as C,numpy as np,os,json
import eng_spans
P=Path(__file__).resolve().parent
lib=C.CDLL(str(P/'history.so'))
p=C.c_void_p;i=C.c_int
lib.prime.argtypes=[p,p,i,i,p,i,p,p]
lib.lookup.argtypes=[p,i,p,i,p,p,p,p,p]
lib.scatter.argtypes=[p,i,p,p];lib.scatter.restype=None
def ptr(x):return x.ctypes.data
def clock():return time.perf_counter()
def read_bytes():
    with open('/proc/self/io') as f:return int(next(s.split()[1] for s in f if s.startswith('read_bytes:')))
def check(keys,values):
    assert keys.flags.c_contiguous and keys.dtype==np.int64
    assert values.flags.c_contiguous and values.dtype==np.int16 and values.size==keys.size*128
    assert 0<keys.size<=32768*16 and keys.min()>=0 and keys.max()<160003584
class History:
    def __init__(self,keys,values,mib):
        check(keys,values);start=clock()
        cap=min(keys.size,mib*4096)
        slots=1<<(2*cap-1).bit_length()
        self.idx=np.zeros(slots,'i');self.mask=slots-1
        self.keys=np.empty(cap,'int64');self.values=np.empty((cap,128),'h')
        self.rows=lib.prime(ptr(keys),ptr(values),keys.size,cap,ptr(self.idx),self.mask,ptr(self.keys),ptr(self.values))
        self.built_ms=1000*(clock()-start)
        self.nbytes=self.idx.nbytes+self.keys.nbytes+self.values.nbytes
class Reader:
    def __init__(self,fd,step):
        self.fds=np.full(step*16,fd,'int64')
        self.pos=np.empty(step*16,'int64')
        self.miss=np.empty(step*16,'i')
        self.tmp=np.empty((step*16,128),'h')
    def fetch(self,k,out,h):
        n=k.size
        if not n:return 0
        assert n<=self.fds.size
        if h is None:
            eng_spans.batch_read_spans(self.fds[:n],k.reshape(-1)*256+4096,256,out)
            return n
        misses=lib.lookup(ptr(k),n,ptr(h.idx),h.mask,ptr(h.keys),ptr(h.values),ptr(out),ptr(self.miss),ptr(self.pos))
        if misses:
            eng_spans.batch_read_spans(self.fds[:misses],self.pos[:misses],256,self.tmp)
            lib.scatter(ptr(self.miss),misses,ptr(self.tmp),ptr(out))
        return misses
    def fill(self,keys,out,meta,step,batch,mode,history,table):
        start=clock();reads=0;io=0;total=len(keys)
        hist=history if mode in ('prior','combined') else None
        unit=step//batch if mode in ('split','prior') else step
        try:
            check(keys,out)
            assert total%step==0 and step%batch==0
            for lo in range(0,total,step):
                t=clock()
                for a in range(lo,lo+step,unit):
                    reads+=self.fetch(keys[a:a+unit],out[a:a+unit],hist)
                io+=clock()-t
                meta[0]=lo+step
                if lo+step<total:
                    while min(meta[1],meta[2])<lo+step:
                        if meta[3] or clock()-start>55:raise TimeoutError('TP consumer blocked')
                        time.sleep(.00008)
            return dict(submitted=reads,hit=keys.size-reads,io_ms=io*1000,producer_ms=(clock()-start)*1000)
        except Exception:
            end=int(meta[0]);out[end:]=table[keys[end:]].reshape(-1,2048);meta[0]=total
            raise
def workload(j,docs,ids):
    L=j['length'];b=j['batch'];c=j['chunk'];k=j['edit']
    first=[docs[n]['ids'][:L] for n in j['docs']]
    assert len(first)==b and all(len(t)==L for t in first)
    share=int(j['share']*L)
    first=[first[0][:share]+x[share:] for x in first]
    pos={'head':0,'middle':(L-k)//2,'tail':L-k,'quarter':(L-k)//4}[j['where']]
    second=[]
    for n,x in enumerate(first):
        y=x.copy()
        if k:
            for u in range(pos,pos+k):
                t=200+((x[u]+7919+(0 if u<share else 337*n)+u*31)%19800)
                y[u]=t if t!=x[u] else t+1
        second.append(y)
    return first,second
def ordered(ts,ids,c):
    return np.stack([ids(t).reshape(-1,c,16) for t in ts],axis=1).reshape(-1,16)
