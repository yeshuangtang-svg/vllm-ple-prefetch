from pathlib import Path as P
import json,time,subprocess as sp,sys,fcntl
lock=open('confirm.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not P('confirm').exists()
for _ in range(720):
    a,b=[json.loads(P('guard'+pair+'.json').read_text()) for pair in ['45','67']]
    if a['stage']!='running' and b['stage']!='running':break
    time.sleep(10)
else:raise TimeoutError
assert P('serving/complete').exists()
print('both original queues exited',a,b,flush=True)
# Fresh engine only if the pair is still free. Retain main run release evidence.
P('primary45.json').write_text(json.dumps(a))
print('confirmation starts',time.strftime('%F %T'),flush=True)
rc=sp.call([sys.executable,'-u','guard.py','45','confirm_service.py'])
print('confirmation done',rc,time.strftime('%F %T'))
sys.exit(rc)
