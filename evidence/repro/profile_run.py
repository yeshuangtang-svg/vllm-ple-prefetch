from pathlib import Path as P
import os,random,hashlib,time,sys,json
D=P.cwd()
def main():
 out=D/sys.argv[1];out.mkdir()
 os.environ.update(PROFROOT=str(out))
 (out/'mode').write_text('async')
 (out/'case').write_text('')
 from vllm import LLM,SamplingParams
 import vllm
 assert P(vllm.__file__).resolve().is_relative_to(D/'profile11')
 cfg=json.loads((D/'settings.json').read_text());cfg['model']=os.environ['PLE_SOURCE']
 for k in ('worker_extension_cls','num_gpu_blocks_override','trust_remote_code'):cfg.pop(k,None)
 cfg.update(max_num_batched_tokens=8192,long_prefill_token_threshold=0,max_model_len=131104,gpu_memory_utilization=.82,additional_config={'gdn_prefill_backend':'triton'},engram_config=dict(disk_offload=True,disk_prefetch='packed',disk_direct_io=True))
 cfg['compilation_config'].update(cudagraph_capture_sizes=[128,512,1024,2048,4096,8192],max_cudagraph_capture_size=8192)
 model=LLM(**cfg)
 try:
  for n,seed in [(32768,34322),(131072,34323)]:
   rnd=random.Random(seed)
   ts=[rnd.randrange(200,20000) for _ in range(n)]
   for r in range(-1,5):
    for mode in (['async','packed'] if r%2==0 else ['packed','async']):
     key=f'{n}-{r}' if r>=0 else ''
     (out/'mode').write_text(mode);(out/'case').write_text(key)
     result=model.generate([dict(prompt_token_ids=ts)],SamplingParams(temperature=0,ignore_eos=True,max_tokens=1,detokenize=False),use_tqdm=False)
     (out/'case').write_text('')
     print(n,r,mode,result[0].outputs[0].token_ids,flush=True)
 finally:model.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()

