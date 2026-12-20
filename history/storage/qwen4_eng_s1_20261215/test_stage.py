from common import *
from stage_pr import Stage
t=table()
a=Stage(F,len(t),256,8)
r=np.random.default_rng(177)
x=torch.from_numpy(r.integers(0,len(t),size=(256,16),dtype=np.int64))
x[:40]=x[40:80]
x[0,:]=torch.arange(16)
y=x.clone();y[:32]=x[-32:]
for mode in ('sync','exact','partial','miss','no_prediction'):
    a._overlap=mode!='sync'
    if mode in ('exact','partial','miss'):
        a._next_ids.copy_(x if mode=='exact' else y if mode=='partial' else (x+100000)%len(t))
        a.start_next_read(len(x))
    a._gather_host_rows(x)
    assert np.array_equal(a.host.numpy(),t[x.numpy()]),mode
    print(a.backend,mode,'OK')
a.close()
