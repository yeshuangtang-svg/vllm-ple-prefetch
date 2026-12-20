import os,sys,time,subprocess as sp
from common import setup,D,exclusive
from service import serve
def main():
    with exclusive('init_fixed'):setup('fixed')
    # Install the stable QSA control in the fixed-schedule validation worker only.
    f=D/'serve_fixed/vllm/models/qwen4_exp/nvidia/ngram_embedding.py'
    assert f.resolve().is_relative_to((D/'serve_fixed').resolve())
    text=f.read_text()
    # Defer importing the QSA implementation until model construction.
    with f.open('a') as h:h.write("""
_original_init28 = Qwen4ExpPLEDiskOffloadEmbedding.__init__
def _init28(self,*args,**kwargs):
    _original_init28(self,*args,**kwargs)
    if getattr(self, '_overlap', False) and not self._dummy:
        from trace28 import install_stable
        install_stable()
Qwen4ExpPLEDiskOffloadEmbedding.__init__ = _init28
""")
    rc=sp.call([sys.executable,'-u','fixed.py'])
    (D/'fixed/rc').write_text(str(rc))
    print('FIXED_EXIT',rc,flush=True)
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='1'
    os.environ['PYTHONPATH']=os.environ['PYTHONPATH'].split(':',1)[1]
    for _ in range(40):
        usage=sp.check_output(['nvidia-smi','-i','6,7','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if max(map(int,usage.split()))<512:break
        time.sleep(1)
    else:raise RuntimeError('GPUs still in use')
    serve('long')
    if rc:raise RuntimeError('check fixed validation log')
if __name__=='__main__':main()
