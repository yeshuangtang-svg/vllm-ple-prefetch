from pathlib import Path as P
import sys,os,json,random,hashlib,time
D=P.cwd()
def main():
 name,arm,stable,fault=sys.argv[1:]
 out=D/name
 out.mkdir()
 os.environ.update(AUDIT_ROOT=str(out),STABLE7=stable,FAULT7=fault)
 from vllm import LLM,SamplingParams
 import vllm
 assert P(vllm.__file__).resolve().is_relative_to(D/('fullprobe_'+arm)),vllm.__file__
 cfg=json.loads((D/'settings.json').read_text());cfg['model']=os.environ['PLE_SOURCE']
 cfg.pop('worker_extension_cls',None);cfg.pop('trust_remote_code',None)
 cfg.pop('num_gpu_blocks_override',None)
 cfg.update(max_num_batched_tokens=8192,long_prefill_token_threshold=0,max_model_len=131104,gpu_memory_utilization=.82,additional_config={'gdn_prefill_backend':'triton'},engram_config={'disk_offload':True})
 if arm=='buf':cfg['engram_config'].update(disk_prefetch='packed')
 if arm in ('p28','async'): cfg['engram_config'].update(disk_prefetch='packed' if arm=='p28' else 'async',disk_direct_io=True)
 cfg['compilation_config'].update(cudagraph_capture_sizes=[128,512,1024,2048,4096,8192],max_cudagraph_capture_size=8192)
 (out/'cfg.json').write_text(json.dumps(cfg))
 model=LLM(**cfg)
 try:
  jobs={j['tag']:j for j in json.loads((D/'plan.json').read_text())}
  for tag in (['long02'] if name.startswith('fault128') else ['long01'] if fault=='1' else ['long01','long02','long00','long04']):
   j=jobs[tag]
   rng=random.Random(j['seed'])
   ts=[[rng.randrange(200,20000) for _ in range(j['length'])] for _ in range(j['batch'])]
   assert hashlib.sha256(json.dumps(ts,separators=(',',':')).encode()).hexdigest()==j['sha256']
   for i in range(1 if fault=='1' or tag not in ('long01','long02') else 3):
    key=f'{tag}_{i}'
    (out/'case').write_text(key)
    params=SamplingParams(temperature=0,ignore_eos=True,max_tokens=8,detokenize=False,logprobs=5)
    result=model.generate([dict(prompt_token_ids=t) for t in ts],params,use_tqdm=False)
    (out/'case').write_text('')
    rows=[dict(tokens=list(r.outputs[0].token_ids),top5=[sorted((k,v.logprob) for k,v in row.items()) for row in r.outputs[0].logprobs]) for r in result]
    assert len(rows)==len(ts) and all(len(r['tokens'])==8 for r in rows)
    (out/f'{key}.json').write_text(json.dumps(rows))
    print('MEASURED',key,time.strftime('%T'),flush=True)
  if not int(stable):
   for tag in ['long01','long02']:
    j=jobs[tag];rng=random.Random(j['seed'])
    seq=[rng.randrange(200,20000) for _ in range(j['length'])]
    ref=json.loads((D/'forced_tokens.json').read_text())[tag]
    key=tag+'_forced'
    (out/'case').write_text(key)
    p=SamplingParams(temperature=0,ignore_eos=True,max_tokens=8,detokenize=False)
    resp=model.generate([dict(prompt_token_ids=seq)],p,use_tqdm=False)[0].outputs[0]
    (out/'case').write_text('')
    generated=list(resp.token_ids)
    (out/(key+'.json')).write_text(json.dumps(generated))
    assert generated==ref,(key,generated,ref)
    print('FORCED_HISTORY_OK',key,flush=True)
 finally:model.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()

