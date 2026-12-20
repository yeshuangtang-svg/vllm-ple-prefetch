from pathlib import Path
import shutil
d=Path('main/vllm/models/qwen4_exp/nvidia')
shutil.copy2('flashple_aio.cpp','main/csrc/flashple_aio.cpp')
shutil.copy2('flashple_direct.py',d)
p=d/'ngram_embedding.py'
t=p.read_text()
if 'FLASHPLE_DIRECT' not in t:
 t=t.replace('        self._shard_size = 0','        self._direct = os.getenv("FLASHPLE_DIRECT") == "1"\n        self._shard_size = 0',1)
 t=t.replace('self._fds[path] = os.open(path, os.O_RDONLY)','flags = os.O_RDONLY | (os.O_DIRECT if self._direct else 0)\n                    self._fds[path] = os.open(path, flags)')
 t=t.replace('        page, row_bytes = mmap.PAGESIZE, rows.shape[1]', '''        if getattr(self, "_direct", False):
            from .flashple_direct import direct_read

            direct_read(fds, bases, shard, local, rows)
            return
        page, row_bytes = mmap.PAGESIZE, rows.shape[1]''')
 assert t.count('self._direct')==2
 p.write_text(t)
p=d/'ple_prefetch.py'
t=p.read_text()
if 'FLASHPLE_SPANS' not in t:
 t=t.replace('from concurrent.futures','import os\nfrom concurrent.futures').replace('    for live in active:', '''    if os.getenv("FLASHPLE_SPANS", "1") == "0":
        return [(0, n)]
    for live in active:''')
 p.write_text(t)
