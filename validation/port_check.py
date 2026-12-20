"""Prepare a diagnostic-only copy of both #66941 arms on matched schedules."""
from pathlib import Path
import os, shutil
src=Path(os.environ['KIT'])/'../evidence/repro'
for f in ('plan.json','forced_tokens.json','settings.json','audit_probe.py','auditreport2.py'):
    shutil.copyfile(src/f,f)
for key,env in (('base','PR_TREE'),('p28','PORT_TREE')):
    dest=Path('probe_'+key)/'vllm'
    shutil.copytree(Path(os.environ[env])/'vllm',dest,symlinks=True)
    p=dest/'v1/worker/gpu/model_runner.py'
    tag='        if self.masked_token_ids is not None:\n            logits.index_fill_'
    s=p.read_text()
    assert s.count(tag)==1, [l for l in s.splitlines() if 'masked_token' in l]
    p.write_text(s.replace(tag,'        from audit_probe import logits7\n        logits7(logits, global_input_batch)\n'+tag))
    p=dest/'models/qwen4_exp/nvidia/ngram_embedding.py'
    tag='        self._shards.clear()\n        self._bound = True'
    s=p.read_text()
    assert s.count(tag)==1
    p.write_text(s.replace(tag,tag+'\n        from audit_probe import attach\n        attach(self)'))
s=(src/'long11.py').read_text()
a=s.index(" if arm in ('p28','async'):")
b=s.index(" cfg['compilation_config']",a)
s=s[:a]+""" cfg['engram_config'].update(disk_offload_reader='auto',disk_offload_threads=16,disk_offload_queue_depth=16,disk_offload_overlap=True)
"""+s[b:]
# Include a real eight-request replay with fixed submission order.
s=s.replace("  jobs={","""  import fcntl
  lock=open(os.environ.get('IO_LOCK','io.lock'),'a')
  def generate(*a,**kw):
   fcntl.flock(lock,fcntl.LOCK_EX)
   try:return model.generate(*a,**kw)
   finally:fcntl.flock(lock,fcntl.LOCK_UN)
  jobs={""").replace('    result=model.generate(', '    result=generate(')
a=s.index('  if not int(stable):')
s=s[:a]+"""  from bench import tokens
  for n,sizes in enumerate([[2048,16384],[512,2048,4096,16384],[512,1024,2048,4096]*2]):
   key=f'longmix{n}'
   (out/'case').write_text(key)
   seqs=[dict(prompt_token_ids=tokens(m,34322+17*k)) for k,m in enumerate(sizes)]
   responses=generate(seqs,params,use_tqdm=False)
   (out/'case').write_text('')
   rows=[dict(tokens=list(r.outputs[0].token_ids)) for r in responses]
   assert len(rows)==len(sizes) and all(len(r['tokens'])==8 for r in rows)
   (out/f'{key}.json').write_text(json.dumps(rows))
   print('MEASURED',key,flush=True)
"""+s[a:]
Path('port_long.py').write_text(s)
shutil.copyfile(Path(os.environ['KIT'])/'bench.py','bench.py')
