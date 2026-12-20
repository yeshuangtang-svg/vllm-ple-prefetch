import json,sys,os
from pathlib import Path as P
D=P(__file__).resolve().parent
U=D.parent.parent
def config(kind,arm):
 cfg=json.loads((U/'settings.json').read_text())
 cfg.pop('worker_extension_cls',None)
 if kind=='long':
    cfg.pop('num_gpu_blocks_override',None)
    cfg.update(max_num_batched_tokens=8192,long_prefill_token_threshold=0,max_model_len=131104,gpu_memory_utilization=.82)
    sizes=[128,512,1024,2048,4096,8192]
 else:
    cfg.update(max_num_batched_tokens=1024,long_prefill_token_threshold=512,max_model_len=9216,gpu_memory_utilization=.69,num_gpu_blocks_override=1200)
    sizes=[128,512,1024]
 cfg['compilation_config'].update(cudagraph_capture_sizes=sizes,max_cudagraph_capture_size=max(sizes))
 if arm in ['B','Bdirect']:
    if arm=='B':cfg['engram_config']['disk_offload_reader']='buffered'
 else:
    cfg['engram_config']=dict(disk_offload=True)
    if arm in ('C','P'):cfg['engram_config']['disk_direct_io']=True
    if arm in ('F','C','P'):cfg['engram_config']['disk_prefetch']='async' if arm=='C' else 'packed'
 return cfg
def tree(arm):
 return {'A':D/'main','B':U/'upstream','Bdirect':U/'upstream','C':D/'candidate','D':D/'candidate'}[arm]
def use(src):
 os.environ['PYTHONPATH']=str(src)+':'+os.environ['PYTHONPATH']
 sys.path.insert(0,str(src))
 os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
def smoke(arm):
 use(tree(arm))
 import vllm,torch
 from vllm import LLM,SamplingParams
 print('RUNTIME',vllm.__file__,torch.__version__,flush=True)
 llm=LLM(**config('long',arm))
 try:
    ts=[[430+(i%17000) for i in range(9216)]]
    for k in range(2):
        out=llm.generate([dict(prompt_token_ids=t) for t in ts],SamplingParams(temperature=0,ignore_eos=True,max_tokens=3,detokenize=False),use_tqdm=False)
        print('SMOKE',out[0].outputs[0].token_ids,flush=True)
 finally:llm.llm_engine.engine_core.shutdown()
if __name__=='__main__':smoke(sys.argv[1])
