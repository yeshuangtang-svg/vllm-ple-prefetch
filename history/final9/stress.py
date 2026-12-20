import json,sys,threading,time,random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def run(s):
 # Exercise disconnects after the first token, before the engine finishes decode.
 def client(i):
  n=[129,512,513,1536,3072,8192][i%6]
  rng=random.Random(933+i)
  t=[rng.randrange(200,20000) for _ in range(n)]
  if i%8:
   return [i,n,'done',s.send(t,16,threading.Barrier(1),0,time.perf_counter())['digest']]
  body=json.dumps(dict(model='plelab',prompt=t,temperature=0,max_tokens=128,ignore_eos=True,stream=True,return_token_ids=True,add_special_tokens=False)).encode()
  req=s.urllib.request.Request(s.url+'/v1/completions',body,{'Content-Type':'application/json'})
  with s.urllib.request.urlopen(req,timeout=300) as r:
   for line in r:
    if line.startswith(b'data: ') and b'[DONE]' not in line:
     if any(x.get('token_ids') for x in json.loads(line[6:]).get('choices',[])):return [i,n,'disconnect']
  raise RuntimeError('no tokens')
 with (s.T/'stress.jsonl').open('x') as out:
  for i in range(8):
   with ThreadPoolExecutor(12) as pool:
    for x in pool.map(client,range(i*12,(i+1)*12)):print(json.dumps(x),file=out,flush=True)
   with s.urllib.request.urlopen(s.url+'/health',timeout=20) as r:assert r.status==200
  time.sleep(3)
  for i in (1,3,5):print(json.dumps(client(i)),file=out)
