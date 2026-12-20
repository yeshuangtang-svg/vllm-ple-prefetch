from pathlib import Path as P
src=P('audit_probe.py').read_text()
insert=""" original_stage=e.stage_rows
 def audited_stage(n):
  original_stage(n)
  if case():
   record('device',[n,{k:digest(staging[:n]) for k,(staging,host) in e._planes.items()}])
 e.stage_rows=audited_stage
"""
src=src.replace(" gather=e._gather_host_rows",insert+" gather=e._gather_host_rows")
P('audit11.py').write_text(src)
for arm in ['base','async','p28']:
 root=P(f'native_probe_{arm}')
 import shutil
 shutil.copytree(f'probe_{arm}',root,symlinks=True)
 for p in ('vllm/models/qwen4_exp/nvidia/ngram_embedding.py','vllm/v1/worker/gpu/model_runner.py'):
  t=root/p
  t.write_text(t.read_text().replace('from audit_probe import','from audit11 import'))
s=P('long11.py').read_text().replace("D/('probe_'+arm)","D/('native_probe_'+arm)")
s=s.replace("['long01','long02','long00','long04']","['long01','long02','long00']").replace('else 3):','else 2):')
s=s.replace("if not int(stable):","if not int(stable):")
P('native11.py').write_text(s)

