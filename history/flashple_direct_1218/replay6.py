"""Recreate a fresh HTTP trial directory from the archive; run from extracted root."""
import json,sys,os,subprocess,shutil
from pathlib import Path
root=Path.cwd()
if len(sys.argv)!=6:raise SystemExit("usage: replay6.py NEWDIR MODEL MAIN_WITH_PATCH PR_TREE SHARED_TRANSFORMERS")
dst,model,main,pr,shared=[Path(x).resolve(strict=True) if i else Path(x).resolve() for i,x in enumerate(sys.argv[1:])]
assert (main/'vllm/models/qwen4_exp/nvidia/_flashple_aio.so').is_file()
assert (pr/'vllm/fs_io_C.abi3.so').is_file()
dst.mkdir(mode=0o700)
d=dst/'build/direct_1218'
d.mkdir(parents=True)
(dst/'model-view').symlink_to(model,target_is_directory=True)
(d/'main').symlink_to(main,target_is_directory=True)
(d.parent/'serving_1218').mkdir()
(d.parent/'serving_1218/pr').symlink_to(pr,target_is_directory=True)
(d.parent/'serving_1218/shared').symlink_to(shared,target_is_directory=True)
shutil.copyfile('settings.json',dst/'settings.json')
(dst/'accept_p28_1217').mkdir()
for f in ('serial5.py','conf.py','srv4.py','observer.py','audit6.py','summary6.py','native_serial.jsonl','jobs.json','text_ids.json'):
 shutil.copy2(f,d)
shutil.copy2('native_serial.jsonl',d.parent/'serving_1218/serial.jsonl')
(d/'serve6.py').write_text(Path('serve6.py').read_text().replace('r2_short_A/serial.jsonl','serial.jsonl'))
t=Path('cases31.py').read_text()
t=t[:t.index('    corpus=')]+"""    if j['source']=='doc':return json.loads(P('text_ids.json').read_text())[j['tag']]
"""+t[t.index('    ts=[]'):]
t=t[:t.index('def plan(')]+"""def plan(kind):return list(json.loads(P('jobs.json').read_text()).values())
"""+t[t.index('def fixed('):]
(d/'cases31.py').write_text(t)
shutil.copy2('build/guard_ci.py',d.parent)
shutil.copy2('queue6.sh',d)
s=Path('run6.sh').read_text().replace('source toolchain.sh','ROOT=$PWD')
s=s[:s.index('test -f built.ok')]+s[s.index('cd direct_1218'):]
(d/'run6.sh').write_text(s)
(d/'checked.ok').touch()
subprocess.run(['bash','direct_1218/queue6.sh'],cwd=d.parent,check=True)
for script in ('audit6.py','summary6.py'):subprocess.run([sys.executable,script],cwd=d,check=True)
