# SPDX-License-Identifier: Apache-2.0
import numpy as np, ctypes as C, time
from pathlib import Path
import eng_spans
lib=C.CDLL(str(Path(__file__).with_name('reuse.so')))
p=C.c_void_p
lib.build.argtypes=[p,C.c_int,C.c_int,p,C.c_uint32,p,p,C.c_int]
lib.build.restype=C.c_int
lib.place.argtypes=[C.c_int,C.c_int,p,p,p]
lib.place.restype=None
def addr(a):return p(a.ctypes.data)
def producer(mode,stage,a,out,meta,step,table):
    t=time.perf_counter()
    try:
        assert a.dtype==np.int64 and a.flags.c_contiguous and a.shape==(len(a),16)
        assert out.flags.c_contiguous and out.dtype==np.int16 and out.shape==(len(a),2048)
        assert 0<=a.min() and a.max()<len(table) and 0<step<=len(a)<=32768 and len(a)%step==0
        fd=stage._fds['table']
        fds=np.full(step*16,fd,dtype=np.int64)
        raw=mode in ('direct','stream')
        if not raw:
            slots=1<<(a.size*2-1).bit_length()
            index=np.zeros(slots,dtype='i')
            src=np.empty(a.size,dtype='i')
            packed=np.empty((step*16,128),dtype='h')
            pos=np.empty(step*16,dtype='int64')
        nread=0; io=0; first=None
        for lo in range(0,len(a),step):
            hi=lo+step
            if raw:
                pos=a[lo:hi].reshape(-1)*256+4096
                dst=out[lo:hi]
                n=pos.size
            else:
                n=lib.build(addr(a),lo*16,hi*16,addr(index),slots-1,addr(src),addr(pos),mode=='reuse')
                dst=packed
            if n:
                ts=time.perf_counter()
                eng_spans.batch_read_spans(fds[:n],pos[:n],256,dst)
                io+=time.perf_counter()-ts
            if not raw:lib.place(lo*16,hi*16,addr(src),addr(dst),addr(out))
            nread+=n
            meta[0]=hi
            if first is None:first=time.perf_counter()-t
            if mode=='direct' and hi<len(a):
                while min(meta[1],meta[2])<hi:
                    if meta[3] or time.perf_counter()-t>50:raise RuntimeError('consumer stalled')
                    time.sleep(.00008)
        return dict(io_ms=io*1000,first_ms=first*1000,producer_ms=(time.perf_counter()-t)*1000,submitted_rows=nread,reused_rows=a.size-nread)
    except Exception:
        # Unblock both tensor-parallel ranks. Error is re-raised and never scored.
        lo=int(meta[0])
        out[lo:]=table[a[lo:]].reshape(len(a)-lo,2048)
        meta[0]=len(a)
        raise
