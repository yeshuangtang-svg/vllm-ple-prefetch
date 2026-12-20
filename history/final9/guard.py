import sys,os,json,time,subprocess as sp,signal,fcntl
from pathlib import Path as P
tag,*args=sys.argv[1:]
lock=open('gpu23.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX)
def smi(field):
    return sp.check_output(['nvidia-smi','-i','2,3','--query-'+field,'--format=csv,noheader,nounits'],text=True).strip()
def state(phase,**kw):
    r=dict(phase=phase,time=time.strftime('%F %T'),gpu=smi('gpu=index,memory.used,utilization.gpu'),owners=smi('compute-apps=pid'),**kw)
    P(tag+'.json').write_text(json.dumps(r));print(r,flush=True)
    return r
for i in range(4320):
    info=state('waiting')
    if not info['owners'] and all(int(t.split(',')[1])<512 for t in info['gpu'].splitlines()):break
    time.sleep(20)
else:raise TimeoutError('GPU 2,3 busy')
p=sp.Popen(['bash',*args],start_new_session=True)
def stop(*args):raise SystemExit(2)
signal.signal(signal.SIGTERM,stop)
rc=-1
try:
    state('running',pid=p.pid)
    rc=p.wait(timeout=5400)
finally:
    for sig,n in [(signal.SIGTERM,20),(signal.SIGKILL,4)]:
        try:os.killpg(p.pid,sig)
        except ProcessLookupError:break
        for _ in range(n):
            p.poll()
            try:os.killpg(p.pid,0)
            except ProcessLookupError:break
            time.sleep(1)
    time.sleep(3)
    state('finished' if rc==0 else 'failed',rc=rc)
sys.exit(rc)
