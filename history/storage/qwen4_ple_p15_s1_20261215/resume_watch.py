from pathlib import Path as P
import json,time,os,fcntl,traceback
lock=open('continue.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def report(s):
 print(time.strftime('%F %T'),s,flush=True)
 P('continuation.state').write_text(s)
def hist():return json.loads(P('history67.json').read_text())
def stopped():return any(P(x).exists() for x in ('PAUSE','PAUSE67','../qwen4_local_s1_20261214_67/PAUSE'))
def sleep():
 time.sleep(6)
 if stopped():raise SystemExit('paused')
 if not P('/proc/'+P('apc.pid').read_text().strip()).exists():raise SystemExit('sidecar no longer resident')
def supervise():
 # First window already running with v1 in memory.
 marker=P('P17.wait')
 while True:
    report('waiting_for_P17')
    while marker.exists() or P('apc.state').read_text() in ('running','loading','ready',''):sleep()
    status=P('apc.state').read_text()
    done=len(list(P('.').glob('P17_*.done')))
    if done>=15:report('complete_resident');return
    if status=='case_error':
        log=P(P('apc.latest').read_text().strip()).read_text(errors='ignore')[-3500:]
        if '8192' not in log or 'length' not in log or not P('P17_4096_different.done').exists() or P('apc_plan_v2.json').exists():
            report('diagnose_apc_error');return
        report('8192_token_context_limit_use_8191')
    elif status!='completed_resident' or not P('apc.incomplete').exists():
        report('stopped_'+status);return
    P('apc.incomplete').unlink(missing_ok=True)
    d=hist()
    target=min(14 if done==5 and not P('apc_plan_v2.json').exists() else d['finished']+40,d['total'])
    report('allow_P15_P16_until_'+str(target))
    while True:
        d=hist()
        if d['status']=='completed_resident' or (d['status']=='running' and d['finished']>=target):break
        if d['status']=='blocked':raise SystemExit(d)
        sleep()
    assert not P('apc.go').exists()
    marker.touch(exist_ok=False)
    fired=False
    try:
        for _ in range(350):
            if hist()['status'] in ('p17_window','completed_resident'):break
            sleep()
        else:raise TimeoutError()
        if stopped():return
        P('apc.go').touch(exist_ok=False)
        fired=True
        report('resume_P17_after_'+str(done))
    finally:
        if not fired:marker.unlink(missing_ok=True)
    sleep()
supervise()
