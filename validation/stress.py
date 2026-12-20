"""Run separately from timing, with the candidate extension built in-place."""
from pathlib import Path
import os, tempfile, gc
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from vllm.fs_io_C import read_ple_rows
def count(dir):
    return len(os.listdir('/proc/self/'+dir))
def check(i):
    n=[1,16,17,33,512][i%5]
    rng=np.random.default_rng(i)
    off=4081
    content=rng.bytes(512*256)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'test.bin'
        path.write_bytes(bytes(off)+content)
        fd=os.open(path,os.O_RDONLY|os.O_DIRECT)
        try:
            idx=np.sort(rng.integers(0,512,n,dtype=np.int64))
            dst=np.full((n,256),255,dtype=np.uint8)
            inputs=np.array([fd],np.int64),np.array([off],np.int64),np.zeros(n,np.int64)
            if i%3==0:
                try:
                    read_ple_rows(*inputs,idx+1024,dst)
                except ValueError as exc:
                    assert 'truncated' in str(exc)
                else:raise AssertionError('short read accepted')
            read_ple_rows(*inputs,idx,dst)
            assert dst.tobytes()==b''.join(content[j*256:(j+1)*256] for j in idx)
        finally:
            os.close(fd)
if __name__=='__main__':
    check(0)
    warm=count('fd'),count('task')
    check(4)
    high=count('fd'),count('task')
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check,range(60)))
    gc.collect()
    final=count('fd'),count('task')
    print('warm, full, after (fd,threads):',warm,high,final)
    assert final==high and warm[0]==high[0] and high[1]-warm[1]==15
    print('PASS: 60 verified gathers, 20 intentional EOF errors, 4 callers')
