"""Independent signed-int64 reference for EOS, overflow and chunk boundaries."""
from ctypes import CDLL,c_int32,c_int64,c_int,c_void_p
import random
rng=random.Random(122)
lib=CDLL('./hash.so')
h=lib.hashids
h.argtypes=[c_void_p,c_int,c_int,c_int]+[c_void_p]*4
h.restype=None
tests=0
for N in [1,2,3,31,1025,10000]:
 eos=248044
 x=(c_int32*N)(*(rng.choice([rng.randint(0,248319),eos,0,1,rng.randint(0,248319)]) for i in range(N)))
 m=(c_int64*3)(*(rng.randrange(2**60,2**62) for i in range(3)))
 sizes=(c_int64*16)(*(rng.randint(1024,4000000) for _ in range(16)))
 offset=(c_int64*16)(*(i*4000000 for i in range(16)))
 chunks=sorted({0,N}|{rng.randrange(N) for _ in range(30)})
 for a,b in zip(chunks,chunks[1:]):
  out=(c_int64*((b-a)*16))()
  h(x,a,b-a,eos,m,sizes,offset,out)
  for i in range(a,b):
   prev=x[i-1] if i>=1 else eos
   prev2=x[i-2] if i>=2 and prev!=eos else eos
   for j in range(16):
    val=x[i]*m[0]^prev*m[1]^(prev2*m[2] if j>=8 else 0)
    assert out[16*(i-a)+j]==c_int64(val).value%sizes[j]+offset[j]
    tests+=1
print('PASS',tests,'CPU hash slots')
