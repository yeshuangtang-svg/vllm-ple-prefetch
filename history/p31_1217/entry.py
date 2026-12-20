import sys,subprocess as sp,os,json,time
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES'].count(',')==1
sp.run([sys.executable,'selftest.py'],check=True)
for kind in ['long','short']:
    print('LAUNCH',kind,flush=True)
    sp.run([sys.executable,'-u','-c',f'from service import serve;serve("{kind}")'],check=True)
    assert Path(kind,'complete').exists()
    time.sleep(6)
    sp.run([sys.executable,'report.py'],check=True)
print('QUEUE_COMPLETE',flush=True)
