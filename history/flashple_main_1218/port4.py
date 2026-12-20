"""Comparator E. Preserve the main version of model compute. Change just PLE."""
from pathlib import Path as P
import shutil
D=P.cwd()
V=D/'port'/'vllm'
B=D.parent/'upstream'/'vllm'
shutil.copytree(D/'main'/'vllm',V,symlinks=True)
for src in ['models/qwen4_exp/nvidia/ngram_embedding.py','models/qwen4_exp/nvidia/model_state.py']:
    assert not (V/src).is_symlink()
    shutil.copyfile(B/src,V/src)
fn='config/engram.py'
a=(V/fn).read_text()
b=(B/fn).read_text()
key='    embedding_across_dp: bool'
assert a.count(key)==1
fields=b[b.index('    disk_offload_reader:'):b.index(key)]
assert 'disk_offload_overlap:' in fields
a=a.replace(key,fields+key)
compile(a,fn,'exec')
(V/fn).write_text(a)
print('port ready')
