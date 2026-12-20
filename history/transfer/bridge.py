from pathlib import Path
import runpy
N=Path('/opt/flashple/evaluations/qwen4_flashple_2126_s1_20261216')
def run(llm,j):
    script={'transfer':'transfer.py','P25':'schedule.py','P26':'tail.py'}[j['study']]
    runpy.run_path(str(N/script))['run'](llm,j)
