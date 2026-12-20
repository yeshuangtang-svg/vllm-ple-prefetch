from private_io import D,orig,target,files
from pathlib import Path
import json
assert D==Path('$LAB/flashple_ci_1218/final9')==Path.cwd()
assert (D/'private.ok').exists() and target==D/'bench-view' and target.resolve()==target
assert len(files)==11 and sorted(json.loads((D/'private.json').read_text()))==files
items=list(target.iterdir())
assert {p.name for p in items}=={p.name for p in orig.iterdir()}
for p in items:
 source=orig/p.name
 if p.name in files:
  assert p.is_file() and not p.is_symlink() and not p.samefile(source) and p.stat().st_nlink==1 and source.stat().st_size==p.stat().st_size
 else:
  assert p.is_symlink() and p.samefile(source)
for p in items:p.unlink()
target.rmdir()
print("Removed private benchmark shards and symlinks only.")
