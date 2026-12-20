import json, subprocess as sp, hashlib
from pathlib import Path as P
def git(path,*args): return sp.check_output(['git','-C',str(path),*args])
d=P.cwd()
pr=d.parent/'serving_1218/pr'
tree=d.parent.parent/'upstream'
a=git(tree,'rev-parse','HEAD').decode().strip()
b=git('main','rev-parse','HEAD').decode().strip()
assert a=='781b1a7880c5ff62db0ff0cc49a4b27a161acb55'
assert b=='afee139e11ffa76a02bb426246aa46fb190eca6f'
dif=[];checked=0
for line in git(tree,'ls-tree','-r','HEAD','--','vllm','csrc').splitlines():
 info,key=line.split(b'\t',1)
 if not key.endswith((b'.py',b'.cpp',b'.cu',b'.h',b'.cuh')):continue
 name=key.decode()
 f=pr/name
 checked+=1
 if not f.exists():dif.append((name,'missing'));continue
 x=f.read_bytes()
 if hashlib.sha1(b'blob %d\0'%len(x)+x).hexdigest()!=info.split()[-1].decode():dif.append((name,'different'))
patch=P("flashple-direct.patch").read_bytes()
assert patch==git('main','diff','--binary')
out=dict(main=b,pr=a,pr_source_files=checked,pr_diff=dif,patch_sha256=hashlib.sha256(patch).hexdigest(),ssd=P('/sys/class/block/nvme2n1/queue/logical_block_size').read_text().strip())
P('versions6.json').write_text(json.dumps(out,indent=2))
print(str(out)[:500])
