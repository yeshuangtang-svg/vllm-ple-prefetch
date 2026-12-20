from pathlib import Path
import json,statistics,hashlib,time,numpy as np,torch
from safetensors import safe_open
M=Path('/opt/flashple/model-list/Qwen4-35B-A3B')
F=Path('../qwen4_ple_ssd_20261209/ple-only.gguf')
S=Path('../qwen4_35b_prefill_stage3_20261209/results/corpus.json')
docs=json.loads(S.read_bytes())
assert hashlib.sha256(S.read_bytes()).hexdigest()=='095b7e629803b7c2c864c890c7a2ee35d023949dad136c063864351d12b7855d'
cfg=json.loads((M/'config.json').read_bytes())['text_config']
eos=cfg['eos_token_id']
def get(n):
    key='model.language_model.layers.1.ple.'+n
    with safe_open(M/json.loads((M/'model.safetensors.index.json').read_bytes())['weight_map'][key],framework='pt') as f:return f.get_tensor(key)
params=[get('ple_embedding.'+k).long() for k in ['layer_multipliers','ngram_heads_vocab_sizes','ngram_heads_offsets']]
def ids(t):
    a,b,c=[p.numpy() for p in params]
    x=np.array(t,np.int64)
    p=np.r_[eos,x[:-1]]
    pp=np.where(p==eos,eos,np.r_[eos,p[:-1]])
    v=x*a[0] ^ p*a[1]
    return np.concatenate([v[:,None]%b[:8]+c[:8],(v^pp*a[2])[:,None]%b[8:]+c[8:]],axis=1)
def table():
    return np.memmap(F,mode='r',offset=4096,dtype='int16').reshape(-1,128)
def save(name,row):
    print(json.dumps(row,ensure_ascii=False))
    with open(name+'.jsonl','a') as f:f.write(json.dumps(row)+'\n')
def bench(funcs,steps=10):
    # Measure preallocated kernels with CUDA graph replay to minimize Python dispatch jitter.
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs={}
    with torch.cuda.stream(stream):
        for name,fn in funcs.items():
            for _ in range(4):fn()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):fn()
            graphs[name]=g
            for _ in range(3):g.replay()
    stream.synchronize()
    out={k:[] for k in funcs}
    for rep in range(10):
        ks=list(graphs)
        for k in ks[::(-1 if rep%2 else 1)]:
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(steps):graphs[k].replay()
            b.record();b.synchronize()
            out[k].append(a.elapsed_time(b)/steps)
    return {'ms':{k:statistics.median(v) for k,v in out.items()},'pairs_ms':out}
if __name__=='__main__':
    from vllm.models.qwen4_exp.common.ops.ple import ple_ngram_ids
    a=table()
    print('GPU',torch.cuda.get_device_name(),torch.__version__,a.shape)
    ps=[x.cuda() for x in params]
    for i,d in enumerate(docs):
        x=ids(d['ids'])
        t=torch.tensor(d['ids'],device='cuda',dtype=torch.long)
        y=ple_ngram_ids(t,torch.tensor([0,len(t)],device='cuda',dtype=torch.int32),torch.full((1,2),eos,device='cuda',dtype=torch.long),*ps,eos,8)
        assert np.array_equal(x,y.cpu().numpy()),i
    size=(len(a)+127)//128
    for j in range(128):
        name='ple_embedding.ngram_embedding.shard_%d.weight'%j
        shard=get(name)
        assert shard.dtype==torch.bfloat16 and len(shard)==size
        ix=np.array([0,size//2,size-1])
        assert np.array_equal(shard[ix].view(torch.int16).numpy(),a[ix+j*size]),j
    save('verify',dict(docs=len(docs),tokens=sum(len(d['ids']) for d in docs),gpu_hash='exact',shard_samples=384,shape=a.shape,torch=torch.__version__,gpu=torch.cuda.get_device_name()))

