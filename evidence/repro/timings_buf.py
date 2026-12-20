import os,sys,json,hashlib,random,time,fcntl,urllib.request,psutil
from pathlib import Path as P
from bench import run,tokens,CASES
from private_io import cold
label,mode,block,group,pid=sys.argv[1:]
block=int(block)
pair=os.environ['CUDA_VISIBLE_DEVICES']
sync=P(group+'.group')
names=sync.read_text().split()
def await_all(suffix):
 for _ in range(1200):
  if all(P(a+'.'+suffix).exists() for a in names):return
  for a in names:
   if P(a+'.state').exists() and '"failed"' in P(a+'.state').read_text():raise RuntimeError('peer failure '+a)
  time.sleep(1)
 raise TimeoutError('barrier '+suffix)
def metrics(where):
 with urllib.request.urlopen('http://127.0.0.1:'+os.environ['PLE_PORT']+'/metrics',timeout=30) as h:
  text=h.read().decode()
 P(label+'.'+where+'.metrics').write_text('\n'.join(x for x in text.splitlines() if x.startswith(('vllm:num_preemptions_total','vllm:cudagraph_step_tokens_count','vllm:cudagraph_step_tokens_sum'))))
def io():
 return sum(c.io_counters().read_bytes for c in psutil.Process(int(pid)).children(recursive=True) if c.is_running())
spec=json.loads(P('inputs.json').read_text())
cases={}
for n,seed in CASES:
 ts=tokens(n,seed)
 assert hashlib.sha256(json.dumps([ts],separators=(',',':')).encode()).hexdigest()==spec[str(n)]
 cases[n]=ts
await_all('ready')
metrics('before')
print('ready',label,time.strftime('%T'),flush=True)
with open('disk11.lock','a') as lock,open(label+'.jsonl','x') as out:
 for r in range(-2,4):
  lengths=list(cases)
  random.Random(315+r+(40 if block==2 else 0)).shuffle(lengths)
  for n in lengths:
   fcntl.flock(lock,fcntl.LOCK_EX)
   try:
    pages=cold() if mode in ('main','buffered','basync','off','bare') else None
    for cache in (['cold','warm'] if pages else ['direct']):
     a=io()
     begin=time.time()
     ms,ids=run(cases[n])
     end=time.time()
     read=io()-a
     row=dict(label=label,mode=mode,block=block,pair=pair,rep=r,n=n,cache=cache,sha=spec[str(n)],ms=ms,ids=ids,pages=pages,start=begin,end=end,io=read)
     print(json.dumps(row),file=out,flush=True)
   finally:fcntl.flock(lock,fcntl.LOCK_UN)
   time.sleep(.1)
  print('block rep',label,r,time.strftime('%T'),flush=True)
metrics('after')

