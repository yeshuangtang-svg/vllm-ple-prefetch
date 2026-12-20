"""P30: request-slot CPU hash cache. Keep P28 unchanged for A and unsupported steps."""
import numpy as np, torch, ctypes as C, os, mmap, struct, time, json, hashlib
from pathlib import Path
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
root=Path(os.environ['PLE_PAGE']).parent
with (root/'control').open('r+b') as f: ctrl=mmap.mmap(f.fileno(),0)
def seq():return struct.unpack_from('<Q',ctrl)[0]
lib=C.CDLL(str(root.parent/'hash.so'))
lib.hashids.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int]+[C.c_void_p]*4
lib.hashids.restype=None
def remember(s,i,tokens):
    if not hasattr(s,'p30'):s.p30={}
    if seq()%4:s.p30[i]=(np.asarray(tokens,dtype=np.int32),{})
    else:s.p30.pop(i,None)
def forget(s,i):
    if hasattr(s,'p30'):s.p30.pop(i,None)

def hashed(m,p,start,n,full,stats):
    x,cache=p
    if not hasattr(m,'_h30'):
        assert m.ngram_size==3 and m.heads_per_ngram==8
        with gpu_sync_allowed():
            m._h30=[z.detach().cpu().long().contiguous().numpy() for z in (m.layer_multipliers,m.ngram_heads_vocab_sizes,m.ngram_heads_offsets)]
        assert [a.size for a in m._h30]==[3,16,16] and min(m._h30[1].flat)>0
    if full and id(m) in cache:return cache[id(m)][start:start+n]
    tic=time.perf_counter_ns()
    off,N=(0,len(x)) if full else (start,n)
    assert 0<=off<off+N<=len(x)
    y=np.empty((N,16),np.int64)
    lib.hashids(x.ctypes.data,off,N,m.eos_token_id,*(a.ctypes.data for a in m._h30),y.ctypes.data)
    stats[4]+=N
    stats[5]+=time.perf_counter_ns()-tic
    if full:
        cache[id(m)]=y
        return y[start:start+n]
    return y

def join(arr):
    return torch.from_numpy(arr[0] if len(arr)==1 else np.concatenate(arr,axis=0))

def record(s,key,ids):
    payload=[s,key,len(ids),hashlib.sha256(ids.numpy().tobytes()).hexdigest()]
    with (root/f'ids{torch.distributed.get_rank()}.jsonl').open('a') as f:f.write(json.dumps(payload)+'\n')

def stage(state,b,r,q,context,orig):
    s=seq()
    mode=s%4
    check=s&4
    if not s:return orig(state.host_staged_modules,b.input_ids,q,context,state._predict_next_chunk(b,r))
    if getattr(state,'_seq30',-1)!=s:
        state._seq30=s
        state.stats30=[s,0,0,0,0,0,0,0,0,0]
        state.rank30=torch.distributed.get_rank()
        if not hasattr(state,'recorded30'):
            (root/f'worker{state.rank30}').write_text(str(os.getpid()))
            state.recorded30=True
    stats=state.stats30
    n=b.num_reqs
    modules=state.host_staged_modules
    m,e=modules[0]
    assert len(modules)==1 and e._overlap
    if not hasattr(e,'_e30'):e._e30=torch.cuda.Event()
    pure=(n>0 and b.has_prefill and b.is_prefilling_np[:n].all() and not b.num_draft_tokens and
          b.num_tokens==b.input_ids.numel() and int(b.num_scheduled_tokens[:n].sum())==b.num_tokens)
    stats[1]+=1
    if pure:stats[2]+=1
    if mode and pure:
        parts=[]
        for i in range(n):
            slot=int(b.idx_mapping_np[i])
            off=int(b.num_computed_prefill_tokens_np[i])
            length=int(b.num_scheduled_tokens[i])
            item=getattr(r,'p30',{}).get(slot)
            if item is None or off+length>len(item[0]) or off!=int(b.num_computed_tokens_np[i]) or len(item[0])!=int(b.prefill_len_np[i]):
                pure=False
                break
            parts.append((item,off,length,min(length,len(item[0])-off-length)))
    if not mode or not pure:
        nxt=state._predict_next_chunk(b,r)
        orig(modules,b.input_ids,q,context,nxt)
        if b.has_prefill and mode:stats[8]+=1
        if check and nxt is not None:record(s,'next',e._next_ids[:nxt[0].shape[0]])
    else:
        stats[3]+=1
        if mode!=3:
            e.copy_ids_to_host(m.compute_ngram_ids(b.input_ids,q,context))
        if mode>=2:
            now=join([hashed(m,item,off,num,True,stats) for item,off,num,rem in parts])
        future=[hashed(m,item,off+num,rem,mode>=2,stats) for item,off,num,rem in parts if rem]
        if future:
            nxt=join(future)
            e._next_ids[:len(nxt)].copy_(nxt)
            stats[6]+=len(nxt)
            if check:record(s,'next',nxt)
        if mode!=3:
            with gpu_sync_allowed():torch.cuda.current_stream().synchronize()
            if check and mode>=2:assert torch.equal(e._host_ids[:b.num_tokens],now),'CPU current ID mismatch'
        if mode==3:
            # Only wait for the previous H2D to finish using the pinned buffer.
            if getattr(e,'_issued30',False):
                with gpu_sync_allowed():e._e30.synchronize()
            e._host_ids[:b.num_tokens].copy_(now)
            stats[7]+=b.num_tokens
        e.stage_rows(b.num_tokens)
        if future:e.start_next_read(len(nxt))
    if mode==3:
        e._e30.record()
        e._issued30=True
    ids=e._host_ids[:b.input_ids.numel()]
    if check:
        record(s,'now',ids)
        live=e._planes['weight'][1][:len(ids)].view(torch.uint8).reshape(-1,256)
        record(s,'weight',live)
        k,inv,sh,loc=e._distinct_ids(ids.flatten())
        buf=torch.empty((len(k),256),dtype=torch.uint8,device='cpu')
        e._read_rows('weight',sh,loc,buf)
        assert torch.equal(live,buf[inv]),'PLE row readback mismatch'
        stats[9]+=1
    struct.pack_into('<10Q',ctrl,4096*(state.rank30+1),*stats)
