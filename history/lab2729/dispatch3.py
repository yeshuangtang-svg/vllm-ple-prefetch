from pathlib import Path
src=Path(__file__).with_name('dispatch2.py').read_text().split("            if 'AssertionError'")[0]
exec(compile(src.replace("'status.json'","'status3.json'").replace("'plan.json'","'plan3.json'")+"""
            raise RuntimeError((tag,msg[-650:]))
        if time.monotonic()-t>5400:raise TimeoutError(tag)
""",__file__,'exec'))
def loop():
    assert all((L/'runs'/('smoke_'+k)/'ok').exists() for k in ['p27','p28','p29'])
    for j in plan:
        if (L/'PAUSE3').exists():state('paused_resident');return
        if result(j)=='done':continue
        stop=L/('STOP3_'+j['lab'])
        if stop.exists():continue
        assert j.get('v3') and result(j)=='pending',j
        try:
            execute(j)
            assert result(j)=='done'
            print('PASS',j['tag'],flush=True)
        except RuntimeError as exc:
            if alive()!='failed_resident' or result(j)!='failed':raise
            stop.write_text(str(exc))
            print('QUARANTINE',exc,flush=True)
    state('completed_resident' if all(result(j)=='done' for j in plan) else 'partial_resident')
try:loop()
except BaseException:
    traceback.print_exc()
    state('blocked');raise
