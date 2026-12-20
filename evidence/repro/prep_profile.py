from pathlib import Path as P
import shutil
if not P("profile11").exists():shutil.copytree('p28/vllm','profile11/vllm',symlinks=True)
p=P('profile11/vllm/models/qwen4_exp/nvidia/ngram_embedding.py')
s=p.read_text()
assert s.count('        self._shards.clear()\n        self._bound = True')==1
p.write_text(s.replace('        self._shards.clear()\n        self._bound = True','        self._shards.clear()\n        self._bound = True\n        from tracker11 import attach\n        attach(self)'))
