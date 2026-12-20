import time,json,os,subprocess,fcntl
from pathlib import Path as P
lock=open('apc.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def acquire():
 m=P('P17.wait');m.touch(exist_ok=False)
 try:
    for _ in range(600):
        d=json.loads(P('history67.json').read_bytes())
        if d['status'] in ('p17_window','completed_resident'):break
        time.sleep(1)
    else:raise TimeoutError()
    for g in [6,7]:
        free=int(subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.free','--format=csv,noheader,nounits']))
        assert free>=24500,free
    P('apc.state').write_text('loading')
    child=subprocess.Popen(['bash','apc.sh'])
    P('apc.pid').write_text(str(child.pid))
    rc=child.wait()
    P('apc.state').write_text('exit '+str(rc))
 finally:m.unlink(missing_ok=True)
acquire()
