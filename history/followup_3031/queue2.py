import json,sys,time,subprocess as sp,fcntl
from pathlib import Path as P
lock=open('p27v2.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not P('adapt2').exists()
for _ in range(900):
    a=json.loads(P('guard67.json').read_text())
    if a['stage']=='finished' and P('confirm.log').exists() and 'confirmation done' in P('confirm.log').read_text():break
    time.sleep(5)
else:raise TimeoutError
assert P('adapt/complete').exists()
P('primary67.json').write_text(json.dumps(a))
print('P27 independent validation',time.strftime('%F %T'))
sys.exit(sp.call([sys.executable,'-u','guard.py','67','adaptive2.py']))
