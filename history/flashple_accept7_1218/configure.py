from pathlib import Path as P
import subprocess as sp,os,sys,hashlib
p=P('job.sh')
s=p.read_text().replace('  case $name in\n  *_full)','  case ${name%_repeat} in\n  *_full)'.replace('\\$','$'))
assert 'case '+chr(36)+'{name%_repeat}' in s
p.write_text(s)
p=P('serve7.py')
s=p.read_text()
if 'from stress import' not in s:
 s=s.replace("        metrics('end')","""        metrics('end')
        if label=='r2_short_P':
            from stress import run
            run(s)
            metrics('after_stress')""")
p.write_text(s)
# Serialize the audit metrics separately from the timed HTTP run.
p=P('audit7.py')
s=p.read_text().replace("if (d/'serial.jsonl').exists() else 0)","if (d/'serial.jsonl').exists() else 0)")
p.write_text(s)
for f in P('.').glob('*.py'):compile(f.read_text(),str(f),'exec')
for f in P('.').glob('*.sh'):sp.run(['bash','-n',str(f)],check=True)
for d in ['probe_base','probe_p28']:
 for f in ['vllm/models/qwen4_exp/nvidia/ngram_embedding.py','vllm/v1/worker/gpu/model_runner.py']:
  p=P(d)/f
  compile(p.read_text(),str(p),'exec')
  assert 'audit_probe' in p.read_text()
assert P('p28.patch').read_bytes()==sp.check_output(['git','-C','main','diff','--binary'])
assert P('probe_p28/vllm/models/qwen4_exp/nvidia/_flashple_aio.so').is_file()
assert P('fault.xml').exists()
assert P('native_serial.jsonl').exists()
assert not P('ready').exists()
print('PREFLIGHT_OK')
