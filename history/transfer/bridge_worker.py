from pathlib import Path
import runpy
N=Path('/opt/flashple/evaluations/qwen4_flashple_2126_s1_20261216')
def apply(worker,method,p):
    if method=='setup':
        script='schedule_worker.py' if 'size' in p else ('tail_worker.py' if 'tail' in p else 'transfer_worker.py')
        worker.fple26=runpy.run_path(str(N/script))['apply']
    return worker.fple26(worker,method,p)
