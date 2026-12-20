"""Check math before major timings. No competing readers during the paired trials."""
from pathlib import Path as P
import sys,time,subprocess as sp,os,json
def update():
    paths=['eqAD','eqCB','eqSmall','eqE','eqEs']
    phase=[json.loads(P(x+'.json').read_text())['phase'] if P(x+'.json').is_file() else None for x in paths]
    if 'failed' in phase or 'expired' in phase:raise RuntimeError(phase)
    return all(t=='finished' for t in phase)
def wait():
    for i in range(540):
        if update():return
        if not i%12:print('Waiting for validation',flush=True)
        time.sleep(10)
    raise TimeoutError
def check(kind):
    for names,suffix in [('ABCD','cross_version'),('ACDE','same_main')]:
        r=sp.run([sys.executable,'compare4.py',kind,*names])
        for f in ['comparison.csv','summary.json']:
            src=P('results')/kind/f
            src.replace(src.with_name(suffix+'_'+f))
        if suffix=='same_main':r.check_returncode()
def run():
    group=sys.argv[1]
    if group=='native':
        wait()
        for k in ['long','short']:check(k)
        P('approved').write_text(time.strftime('%F %T'))
        # Unmodified production trees and the full upstream PR. No instrumentation.
        cmd=['srv4.py','long','native','3','B','D','A','C','Bdirect']
    else:
        wait()
        for i in range(60):
            if P('approved').exists():break
            time.sleep(3)
        else:raise RuntimeError('verification missing')
        if group=='short':
            cmd=['pair4.py','short','paired_s','8','serve000','serve006','serve010','serve015','serve020','serve029']
        else:cmd=['pair4.py','long','paired_l','8','long01','reorder','split']
    print('BENCH',cmd,flush=True)
    os.execv(sys.executable,[sys.executable,'-u',*cmd])
if __name__=='__main__':run()
