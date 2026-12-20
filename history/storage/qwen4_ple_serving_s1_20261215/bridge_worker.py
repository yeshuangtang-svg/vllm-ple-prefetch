from pathlib import Path
import runpy
N=Path('/opt/flashple/evaluations/qwen4_ple_serving_s1_20261215')
def apply(worker,method,p):
    if method=='setup':
        name='live_worker.py' if 'size' in p else 'pqw.py'
        worker.flashple_apply=runpy.run_path(str(N/name))['apply']
    return worker.flashple_apply(worker,method,p)
