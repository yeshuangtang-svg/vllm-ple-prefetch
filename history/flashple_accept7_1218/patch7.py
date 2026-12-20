from pathlib import Path as P
import subprocess as sp
d=P('main/vllm/models/qwen4_exp/nvidia')
f=d/'ngram_embedding.py'
s=f.read_text()
if 'self._direct_sources' not in s:
 s=s.replace('import os\n','import os\nimport weakref\n',1)
 s=s.replace('        self._shard_size = 0','''        self._direct_sources: dict[str, torch.Tensor] = {}
        self._shard_size = 0''',1)
 s=s.replace('''                    flags = os.O_RDONLY | (os.O_DIRECT if self._direct else 0)
                    self._fds[path] = os.open(path, flags)''','''                    self._fds[path] = os.open(path, os.O_RDONLY)
                    weakref.finalize(self, os.close, self._fds[path])''')
 s=s.replace('        self._shards.clear()', '''        if self._direct:
            self._enable_direct()
        self._shards.clear()''',1)
 s=s.replace('    prefetch: DiskPrefetch | None = None','''    def _enable_direct(self) -> None:
        opened: dict[int, int] = {}
        try:
            for fd in self._fds.values():
                opened[fd] = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_DIRECT)
            for name, (fds, _) in self._sources.items():
                self._direct_sources[name] = torch.tensor(
                    [opened[k] for k in fds.tolist()], dtype=torch.long, device="cpu"
                )
        except (OSError, AttributeError) as exc:
            for handle in opened.values():
                os.close(handle)
            self._direct_sources.clear()
            self._direct = False
            logger.warning("PLE direct open unavailable, using buffered reads: %s", exc)
            return
        for handle in opened.values():
            weakref.finalize(self, os.close, handle)

    prefetch: DiskPrefetch | None = None''')
 s=s.replace('''            direct_read(fds, bases, shard, local, rows)
            return''','''            try:
                direct_read(self._direct_sources[name], bases, shard, local, rows)
                return
            except OSError as exc:
                self._direct = False
                logger.warning("PLE direct read failed, retrying buffered: %s", exc)
                # An incomplete read can touch any slot. Refill the entire batch.''')
 assert 'self._direct_sources[name], bases' in s
 f.write_text(s)
 f=d/'ple_prefetch.py'
 t=f.read_text().replace('import os\n','')
 t=t[:t.index('    stop = 0\n')]+'    return [(0, n)]\n\n\n'+t[t.index('class DiskPrefetch:'):]
 t=t.replace('Match whole/prefix/suffix first, then verify individual request spans.', 'Copy a verified whole batch, prefix or suffix; rematch other rows.')
 t=t.replace('    active: tuple[RequestSpan, ...],\n','').replace('_gaps(table, ids, ticket, self.active)','_gaps(table, ids, ticket)')
 f.write_text(t)
for name in ['srv4.py','conf.py','cases31.py','observer.py','serial5.py','serve6.py','audit6.py','summary6.py','native_serial.jsonl','check6.py']:
 out={'serve6.py':'serve7.py','summary6.py':'perf7.py','audit6.py':'audit7.py'}.get(name,name)
 t=(P('../direct_1218')/name).read_text()
 if name=='serve6.py':
  t=t.replace("else '1'\nwanted","else '0'\nwanted")
 if name=='summary6.py':
  t=t.replace("key[2]=='D'","key[2]=='P'")
 if name=='audit6.py':
  t=t.replace("('Bdirect','D')","('Bdirect','P')").replace("data.get('D',{} )","data.get('P',{} )").replace("data.get('D',{})","data.get('P',{})").replace("overlap_D=","overlap_P=")
  t=t.replace("if err or ms", "if err or ms").replace("'PLE lookahead failed',","'PLE direct open unavailable','PLE direct read failed','PLE lookahead failed',")
 P(out).write_text(t)
