from pathlib import Path as P
import sys,os,json,random,hashlib,time,math
D=P.cwd()
def main():
 name,arm=sys.argv[1:3]
 out=D/name
 out.mkdir()
 os.environ.update(AUDIT_ROOT=str(out),STABLE7='1',FAULT7='0')
 from vllm import LLM,SamplingParams
 import vllm
 assert P(vllm.__file__).resolve().is_relative_to(D/('native_probe_'+arm))
 cfg=json.loads((D/'settings.json').read_text());cfg['model']=os.environ['PLE_SOURCE']
 for k in ('worker_extension_cls','num_gpu_blocks_override','trust_remote_code'):cfg.pop(k,None)
 cfg.update(max_num_batched_tokens=2048,long_prefill_token_threshold=0,max_model_len=12288,gpu_memory_utilization=.68,additional_config={'gdn_prefill_backend':'triton'},engram_config={'disk_offload':True})
 if arm!='base':cfg['engram_config'].update(disk_prefetch='packed' if arm=='p28' else 'async',disk_direct_io=True)
 cfg['compilation_config'].update(cudagraph_capture_sizes=[128,512,1024,2048],max_cudagraph_capture_size=2048)
 (out/'cfg.json').write_text(json.dumps(cfg))
 corpus=P(os.environ.get('PLE_CORPUS',str(D/'corpus.json')))
 docs=json.loads(corpus.read_bytes())
 assert len(docs)==18 and sum(len(d['ids'])-1 for d in docs)==76782
 model=LLM(**cfg)
 try:
  for i,d in enumerate(docs):
   ts=d['ids'];key=f'doc{i:02d}'
   (out/'case').write_text(key)
   params=SamplingParams(temperature=0,ignore_eos=True,max_tokens=2,detokenize=False,prompt_logprobs=0)
   result=model.generate([dict(prompt_token_ids=ts)],params,use_tqdm=False)[0]
   logs=result.prompt_logprobs
   assert len(logs)==len(ts)
   score=[-logs[k][ts[k]].logprob for k in range(1,len(ts))]
   assert all(math.isfinite(x) for x in score)
   row=dict(case=key,source=d['id'],sha=hashlib.sha256(json.dumps(ts).encode()).hexdigest(),n=len(score),sum_nll=math.fsum(score),digest=hashlib.sha256(json.dumps(score).encode()).hexdigest(),generated=list(result.outputs[0].token_ids))
   with (out/'scores.jsonl').open('a') as f:print(json.dumps(row),file=f)
   print('EVAL',row['source'],row['n'],flush=True)
   (out/'case').write_text('')
 finally:model.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()

