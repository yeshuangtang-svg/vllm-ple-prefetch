import os,time,json,threading
from pathlib import Path as P
import torch
from vllm.models.qwen4_exp.nvidia import ple_prefetch as pf
from concurrent.futures import Future
from time import perf_counter_ns as now
root=P(os.environ['PROFROOT'])
def attach(table):
 if not table.prefetch:return
 rank=torch.distributed.get_rank()
 if getattr(pf,'instrumented',False):return
 pf.instrumented=True
 context=threading.local()
 orig_read=pf._read
 orig_fetch=pf._fetch
 orig_gaps=pf._gaps
 def read(t,k,pack):
  context.fetched=None
  start=now()
  data=orig_read(t,k,pack)
  end=now()
  data.prof=(end-start,end-context.fetched if pack else 0,sum(x.numel()*x.element_size() for x in data.packed.values()),pack)
  return data
 def fetch(*args):
  v=orig_fetch(*args)
  context.fetched=now()
  return v
 def gaps(*args):
  t=now();a=orig_gaps(*args)
  context.gap_time=now()-t
  context.miss=sum(y-x for x,y in a)
  return a
 pf._read=read;pf._fetch=fetch;pf._gaps=gaps
 job=table.prefetch
 old=job.consume
 def consume(t,ids):
  future=job.pending
  if future is None:return old(t,ids)
  key=(root/'case').read_text().strip()
  t0=now()
  ticket=future.result()
  wait=now()-t0
  bg,pack,extra,packed=ticket.prof
  t0=now();done=old(t,ids);fg=now()-t0
  if key:
   row=dict(case=key,rank=rank,mode='packed' if packed else 'async',n=len(ids),wait_ns=wait,match_gather_ns=fg,bg_ns=bg,pack_ns=pack,extra_bytes=extra,gaps_ns=context.gap_time,miss=context.miss)
   with (root/f'rank{rank}.jsonl').open('a') as f:print(json.dumps(row),file=f)
  return done
 job.consume=consume
 submit=job.submit
 def choose(t,n):
  job.packed=(root/'mode').read_text().strip()=='packed'
  submit(t,n)
 job.submit=choose

