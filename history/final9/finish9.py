import json,hashlib,zipfile,os,sys,time,subprocess as sp
from pathlib import Path as P
def gpu():
 return sp.check_output(['nvidia-smi','-i','2,3','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
for _ in range(8):
 now=gpu()
 if all(list(map(int,x.split(',')[1:]))==[0,0] for x in now.splitlines()):break
 time.sleep(3)
P('released.txt').write_text(now+'\n')
report={p.stem:int(p.read_text()) for p in P('.').glob('*.rc')}
report['servers']=len(list(P('.').glob('r[12]_*_*/complete')))
report['timings']=len(P('trials.csv').read_text().splitlines())-1 if P('trials.csv').exists() else 0
report['gpu']=now
report['stress_records']=len(P('r2_short_P/stress.jsonl').read_text().splitlines()) if P('r2_short_P/stress.jsonl').exists() else 0
report['fault_cases']=sum(len(list(P(label).glob('long*.json'))) for label in ('fault_stable','fault128_stable'))
P('final.json').write_text(json.dumps(report,indent=2))
stamps={}
with zipfile.ZipFile('final9.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in sorted([*P('.').glob('*'),*P('.').glob('*/*')]):
  if len(f.parts)>2 or f.parts[0] in ('main','base','bench-view','probe_base','probe_p28','__pycache__') or f.is_symlink() or not f.is_file() or f.suffix not in ('.py','.sh','.json','.jsonl','.csv','.patch','.xml','.log','.md','.txt','.rc','.metrics'):continue
  if f.stat().st_size>30000000:continue
  b=f.read_bytes();z.writestr(str(f),b);stamps[str(f)]=hashlib.sha256(b).hexdigest()
 z.writestr('checksums.json',json.dumps(stamps,indent=2))
with zipfile.ZipFile('final9.zip') as z:assert not z.testzip()
P('final9.sha256').write_text(hashlib.sha256(P('final9.zip').read_bytes()).hexdigest()+'  final9.zip\n')
print(report,flush=True)
print('QUEUE_FINISHED',time.strftime('%F %T'),flush=True)
