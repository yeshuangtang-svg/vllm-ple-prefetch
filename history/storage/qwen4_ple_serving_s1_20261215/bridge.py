from pathlib import Path
import runpy
N=Path('/opt/flashple/evaluations/qwen4_ple_serving_s1_20261215')
def run(llm,j):
    name='pqd.py' if j['study']=='P18' else 'live_driver.py'
    runpy.run_path(str(N/name))['run'](llm,j)
