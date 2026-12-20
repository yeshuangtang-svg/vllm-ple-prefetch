from common import *
from stage_pr import Stage
from pipeline import producer
a=ids(docs[0]['ids'][:512])
a[128:256]=a[:128]
a[256:]=a[:256]
tb=table()
stage=Stage(F,len(tb),512,8)
try:
 for mode in ('direct','stream','compact','reuse'):
    data=np.empty((len(a),2048),dtype='h')
    meta=np.array([0,len(a),len(a),0],dtype='i')
    info=producer(mode,stage,a,data,meta,128,tb)
    assert meta[0]==len(a) and np.array_equal(data,tb[a].reshape(len(a),2048))
    if mode=='reuse':assert info['submitted_rows']==np.unique(a).size
    print(mode,info,flush=True)
finally:stage.close()
