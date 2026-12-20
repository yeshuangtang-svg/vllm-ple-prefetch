"""Create a fixed-order diagnostic on the two Linux AIO modes."""
import os,shutil
from pathlib import Path
kit=Path(os.environ['KIT'])
for f in ['settings.json','plan.json','audit_probe.py','forced_tokens.json','auditreport2.py']:
    shutil.copyfile(kit/'../evidence/repro'/f,f)
shutil.copyfile(kit/'bench.py','bench.py')
# The harness is shared with the io_uring experiment. Only the backend differs.
tree=Path(os.environ['FLASH_TREE'])
os.environ['PR_TREE']=os.environ['PORT_TREE']=str(tree)
import runpy
runpy.run_path(str(kit/'port_check.py'))
s=Path('port_long.py').read_text()
s=s.replace(" cfg['engram_config'].update(disk_offload_reader='auto',disk_offload_threads=16,disk_offload_queue_depth=16,disk_offload_overlap=True)", """ cfg['async_scheduling']=True
 cfg['engram_config'].update(disk_direct_io=True,disk_prefetch='packed' if arm=='p28' else 'async')""")
assert 'disk_direct_io=True' in s
a=s.index('  jobs={')
b=s.index('  from bench import tokens',a)
s=s[:a]+"""  params=SamplingParams(temperature=0,ignore_eos=True,max_tokens=8,detokenize=False,logprobs=5)
"""+s[b:]
Path('ordered_run.py').write_text(s)
