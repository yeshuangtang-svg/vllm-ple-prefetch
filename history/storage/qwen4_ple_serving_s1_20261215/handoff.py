import os,sys,time,json,fcntl
from pathlib import Path as P
fd=open('handoff.lock','a')
fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
pid=int(P('start45.pid').read_text())
assert P('/proc/%d/cwd'%pid).resolve()==P('../qwen4_local_s1_20261214_45').resolve()
assert json.loads(P('route45.json').read_text())['status']=='running'
assert P('publish.so').is_file()
marker=P('PAUSE45')
with marker.open('x') as f:f.write('transfer-'+str(pid))
try:
 while P('/proc/%d'%pid).exists():
    if json.loads(P('route45.json').read_text())['status']=='blocked':break
    time.sleep(.5)
 with open('../qwen4_pq_s1_20261215/route45.lock','a') as l:fcntl.flock(l,fcntl.LOCK_EX)
finally:
 if marker.read_text()=='transfer-'+str(pid):marker.unlink()
assert json.loads(P('route45.json').read_text())['status']=='blocked'
P('all45.pid').write_text(str(os.getpid()))
os.execv(sys.executable,[sys.executable,'-u','all45.py','45'])
