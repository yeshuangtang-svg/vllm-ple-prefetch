from pathlib import Path as P
import time,os,sys,json,traceback,runpy
def state(t):
 print(time.strftime('%F %T'),t,flush=True)
 P('apc.state').write_text(t)
def main():
 from vllm import LLM
 kw=json.loads(P('../qwen4_local_s1_20261214_67/params.json').read_bytes())
 for k in ['num_gpu_blocks_override','compilation_config']:kw.pop(k,None)
 kw.update(gpu_memory_utilization=.26,cpu_offload_gb=23,kv_cache_memory_bytes=1610612736,max_num_seqs=2,max_model_len=8192,enforce_eager=True,enable_prefix_caching=True,long_prefill_token_threshold=0)
 if P('apc_adjust.json').exists():kw.update(json.loads(P('apc_adjust.json').read_bytes()))
 P('apc_config.json').write_text(json.dumps(kw))
 llm=LLM(**kw)
 state('ready')
 while True:
    if P('apc.go').exists() and P('P17.wait').exists():
        P('apc.go').unlink()
        try:
            state('running')
            runpy.run_path('apc_cases.py')['run'](llm)
            state('completed_resident')
        except Exception:
            traceback.print_exc()
            state('case_error')
        finally:P('P17.wait').unlink(missing_ok=True)
    time.sleep(2)
if __name__=='__main__':main()
