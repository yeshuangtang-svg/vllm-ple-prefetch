from pathlib import Path as P
import os,shutil,subprocess as sp
for kind,src in [('buf','first')]:
 out=P('fullprobe_'+kind)
 out.mkdir(exist_ok=True)
 sp.run(['cp','-a',src+'/vllm',str(out)+'/'],check=True)
 def change(f,old,new):
  p=out/'vllm'/f
  assert not p.is_symlink()
  text=p.read_text()
  assert text.count(old)==1,(p,old)
  p.write_text(text.replace(old,new))
 change('v1/worker/gpu/model_runner.py','        if self.masked_token_ids is not None:\n            logits.index_fill_', '''        from audit11 import logits7
        logits7(logits, global_input_batch)
        if self.masked_token_ids is not None:
            logits.index_fill_''')
 file='models/qwen4_exp/nvidia/ngram_embedding.py'
 change(file,'        self._shards.clear()\n        self._bound = True','''        self._shards.clear()
        self._bound = True
        from audit11 import attach
        attach(self)''')

