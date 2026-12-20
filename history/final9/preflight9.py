import sys,subprocess as sp,json,os,hashlib
from pathlib import Path as P
D=P.cwd()
os.environ['U']=str(D.parent.parent)
assert D.name=='final9' and (D/'private.ok').exists()
from private_io import files,orig,target
assert len(files)==11 and {x.name for x in target.iterdir()}=={x.name for x in orig.iterdir()}
for name in files:assert not (orig/name).samefile(target/name)
for line in P('versions.txt').read_text().splitlines()[:4]:
 h,f=line.split()
 assert hashlib.sha256(P(f).read_bytes()).hexdigest()==h
for name in ['main','base','probe_p28','probe_base','../serving_1218/pr']:
 for binary in ['fs_io_C','_C_stable_libtorch']:
  assert (P(name)/'vllm'/(binary+'.abi3.so')).is_file(),(name,binary)
import srv4 as s
from conf import config
for arm in ('A','Bdirect','C','P','F'):
 c=config('short',arm)
 assert c['tensor_parallel_size']==2 and c['dtype']=='bfloat16' and not c['enable_prefix_caching']
 print(arm,c['engram_config'])
c=0
for kind,wanted in [('short','serve000 serve006 serve010 serve015 serve020 serve029'),('long','long00 long01 long02 reorder split')]:
 jobs={j['tag']:j for j in s.plan(kind)}
 for name in wanted.split():
  j=jobs[name]
  t,h,_=s.fixed(j)
  print(kind,name,list(map(len,t)),j['new'])
  c+=len(t)
print('planned',770,'requests',c*70)
src=P('../accept7/finish.py').read_text().replace('accept7','final9').replace("('main','probe_base'", "('main','base','bench-view','probe_base'").replace("len(list(P('fault_stable').glob('long*.json')))","sum(len(list(P(label).glob('long*.json'))) for label in ('fault_stable','fault128_stable'))")
src=src.replace("sorted(P('.').rglob('*'))", "sorted([*P('.').glob('*'),*P('.').glob('*/*')])")
P('finish9.py').write_text(src)
for p in D.glob('*.py'):compile(p.read_text(),str(p),'exec')
for p in D.glob('*.sh'):sp.run(['bash','-n',str(p)],check=True)
plan=P('plan.sh').read_text()
assert 'aux finish' in plan and 'aux cleanup' in plan
dry=plan[plan.index("py=../buildenv"):].replace('$(cat "final9/ci_$suite.rc")','0')
out=sp.check_output(['bash','-c','set -eu;run(){ echo "RUN $*"; };aux(){ echo "CHECK $*"; };\n'+dry],text=True)
assert out.count('RUN serve_')==20 and out.count('RUN ')==30
P('schedule.txt').write_text('RUN ci_candidate_full\nRUN ci_base_full\n'+out)
print('PREFLIGHT_OK')
