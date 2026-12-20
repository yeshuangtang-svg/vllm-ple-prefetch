from common import *
from vllm import SamplingParams
import concurrent.futures as cf,ctypes as C,tempfile,os,traceback,math
N=Path('/opt/flashple/evaluations/qwen4_flashple_2126_s1_20261216')
def run(llm,job):
    # Never let a validation failure tear down a resident engine.
    try:execute(llm,job)
    except Exception:
        (N/(job['job']+'.error')).write_text(traceback.format_exc())
        traceback.print_exc()

def execute(llm,j):
    tag=j['job'];q=j['study']=='Q';b=j['batch'];c=j['chunk'];step=c*b
    L=j['length'];total=L*b;steps=L//c;threads=j['threads']
    assert 0<step<=4096 and L%c==0 and L<=8192 and total<=32768
    fan=C.CDLL(str(N/'fanpq.so'))
    corpus=json.loads((N.parent/'qwen4_pq_s1_20261215/unseen.json').read_bytes()) if j['bank']=='new' else docs
    engine=llm.llm_engine
    assert not engine.has_unfinished_requests()
    sch=engine.engine_core.engine_core.scheduler
    orig=(sch.scheduler_config.long_prefill_token_threshold,sch.max_num_scheduled_tokens,sch.scheduler_config.max_num_batched_tokens)
    sch.scheduler_config.long_prefill_token_threshold=c
    sch.max_num_scheduled_tokens=step
    sch.scheduler_config.max_num_batched_tokens=step
    rpc=llm.collective_rpc
    def send(method,**kw):return rpc('local_config',args=(method,kw))
    sp=SamplingParams(temperature=0,max_tokens=1,ignore_eos=True,detokenize=False)
    tb=table()
    def ptr(x):return C.c_void_p(x.ctypes.data)
    def log(d):
        with (N/(tag+'.jsonl')).open('a') as f:f.write(json.dumps(d)+'\n')
    def reader(ts,mode,check,meta,data,keys,cap):
        start=time.monotonic()
        try:
            p=0;pages=0;maxscratch=0;trace=[];busy=0.;speed=0.;ahead=2
            while p<total:
                tic=time.monotonic()
                # Publish complete, step-aligned ranges. Only overwrite after both TP consumers acknowledged.
                while True:
                    if meta[3] or time.monotonic()-tic>80:raise RuntimeError('consumer timeout')
                    ack=int(min(meta[1],meta[2]))
                    depth=cap//step
                    if mode=='adaptive':
                        stall=int(max(meta[5],meta[6]))
                        compute=max(.001,(int(meta[4])-stall)/1e6)
                        if speed>0 and meta[4]>0:
                            ahead=max(1,math.ceil(1.4*speed/compute)+int(stall>500))
                        depth=min(depth,ahead)
                    free=depth-(p-ack)//step
                    if free>0:break
                    time.sleep(.00008)
                off=p%cap
                count=int(min(free,depth,(cap-off)//step,(total-p)//step))
                assert count>=1
                m=count*step
                t0=time.monotonic()
                lo=p//b;hi=lo+count*c;pre=max(0,lo-2)
                a=np.stack([ids(t[pre:hi])[lo-pre:].reshape(count,c,16) for t in ts],axis=1).reshape(m,16)
                assert a.flags.c_contiguous
                keys[off:off+m]=a
                if q:
                    data[off:off+m]=tb[a].reshape(m,2048);cnt=a.size;meta[0]=p+m
                else:
                    if mode=='split':
                        ar=a.reshape(count,b,c,16).copy()
                        ar+=np.arange(b,dtype=np.int64)[None,:,None,None]<<29
                        ar=ar.reshape(m,16)
                    else:ar=a
                    cnt=fan.fanpq(bytes(F),ptr(ar),ar.size,m,ptr(data[off:]),ptr(meta),threads,None,2,p,step)
                    assert cnt>0 and meta[0]==p+m
                    maxscratch=max(maxscratch,(1<<(m*32-1).bit_length())*4+2*m*16*4+4096*threads)
                    if check:
                        assert cnt==len(np.unique(ar>>4)),(cnt,m)
                        assert np.array_equal(data[off:off+m],tb[a].reshape(m,2048))
                dt=time.monotonic()-t0
                busy+=dt
                speed=.6*speed+.4*dt/count if speed else dt/count
                trace.append([p,count,int(meta[4]),int(max(meta[5],meta[6])),cnt,round(dt*1e3,3),depth,ack])
                p+=m;pages+=cnt
            return dict(pages=pages,read_ms=1000*busy,producer_ms=1000*(time.monotonic()-start),plan=trace,index_estimate=maxscratch)
        except Exception:
            meta[0]=-1
            raise
    def trial(ts,m,rep,k,buf,pool):
        check=rep==-3;meta,data,keys,cap=buf
        meta[:]=0
        dump=f'{tag}_d{k}_{m}' if q and check else None
        send('before',mode=m,verify=check,q=q,dump=dump,step=step)
        idsout={};lat={};nr=0;future=None;info={}
        start=time.monotonic()
        try:
            if m!='native':future=pool.submit(reader,ts,m,check,meta,data,keys,cap)
            for i,t in enumerate(ts):engine.add_request(str(i),{'prompt_token_ids':t},sp)
            while engine.has_unfinished_requests():
                st=time.monotonic()
                for out in engine.step():
                    if out.outputs[0].token_ids:
                        idsout[out.request_id]=list(out.outputs[0].token_ids)
                        lat[out.request_id]=(time.monotonic()-start)*1e3
                nr+=1;meta[4]=int(1e6*(time.monotonic()-st))
            elapsed=(time.monotonic()-start)*1000
            if future:info=future.result()
        finally:
            meta[3]=1
            workers=send('after')
        assert len(idsout)==b and nr==steps and all(len(x)==1 for x in idsout.values()),(nr,steps,idsout)
        assert len(workers)==2 and all(w['pos']==total and w['calls']==nr and w['ids_ok'] for w in workers),workers
        if q and m not in ('stable','native'):assert all(w['hits']>0 for w in workers),workers
        row=dict(hash_match=True,doc=k,rep=rep,mode=m,ms=elapsed,ttft=lat,tokens=[idsout[str(i)][0] for i in range(b)],steps=nr,capacity_tokens=cap,payload_bytes=cap*4096,key_bytes=cap*128,workers=workers,**info)
        return row
    try:
      rpc('bench_configure',args=('baseline|stable',False))
      import contextlib
      with contextlib.ExitStack() as stack,cf.ThreadPoolExecutor(max_workers=1) as pool:
        buffers={}
        for m in j['modes']+['native']:
            slots={'ring1':1,'ring2':2,'ring4':4,'adaptive':j.get('slots',4)}.get(m,steps)
            cap=min(slots,steps)*step
            if cap in buffers:continue
            tmp=stack.enter_context(tempfile.NamedTemporaryFile(dir='/dev/shm',prefix='pqstudy-'))
            tmp.truncate(4096+cap*4224)
            def mmap(dtype,offset,shape):return np.memmap(tmp.name,mode='r+',dtype=dtype,offset=offset,shape=shape)
            buffers[cap]=(tmp.name,(mmap('i',0,(64,)),mmap('h',4096,(cap,2048)),mmap('int64',4096+cap*4096,(cap,16)),cap))
        current=None
        for k,ix in enumerate(j['docs']):
            ts=[corpus[i]['ids'][:L] for i in ix]
            assert len(ts)==b and all(len(t)==L for t in ts)
            if j.get('share',0):
                s=int(j['share']*L)
                ts=[ts[0][:s]+t[s:] for t in ts]
            if q:
                for t in ts:_=tb[ids(t)]
            def one(m,rep):
                nonlocal current
                cap=min({'ring1':1,'ring2':2,'ring4':4,'adaptive':j.get('slots',4)}.get(m,steps),steps)*step
                path,buf=buffers[cap]
                if current!=path:
                    assert sorted(send('setup',buf=path,capacity=cap))==[0,1]
                    current=path
                    info=send('probe')
                    print('probe',info)
                    assert all(v['reg']==0 and v['pinned'] and v['host_pinned'] and v['backend']=='nccl' and v['p2p'] for v in info),info
                row=trial(ts,m,rep,k,buf,pool)
                if rep==-3:
                    hs=[v.get('hash') for v in row['workers']]
                    assert all(hs)
                    if m!='native':
                        row['hash_match']=hs==[v['hash'] for v in base['workers']]
                        if q:
                            def loadscore(key):
                                a=np.load(N/f'{tag}_d{k}_{key}.npy').astype('float64')
                                return a.reshape(-1,a.shape[-1])[-b:]
                            a=loadscore('native');y=loadscore(m)
                            def lp(x):
                                z=x-x.max(-1,keepdims=True)
                                return z-np.log(np.exp(z).sum(-1,keepdims=True))
                            la=lp(a)
                            row['kl']=float((np.exp(la)*(la-lp(y))).sum(-1).mean())
                            row['max_abs']=float(np.max(abs(a-y)))
                            assert np.isfinite(row['kl'])
                log(row)
                if m!='native' and m!='Q01':
                    assert row['tokens']==base['tokens'] and row.get('hash_match',True),(m,rep,'mismatch')
                return row
            base=one('native',-3)
            good=[]
            for m in j['modes']:
                if m=='native':
                    good.append(m);continue
                result=one(m,-3)
                if m=='Q01' and (result['tokens']!=base['tokens'] or result['kl']>0.001):
                    log(dict(doc=k,rep=-4,mode=m,excluded='quality gate'));continue
                good.append(m)
            for r in range(-2,j['pairs']):
                ring=good if r%2==0 else good[::-1]
                for i in range(len(ring)):one(ring[(i+k+r//2)%len(ring)],r)
    finally:
        send('restore')
        sch.scheduler_config.long_prefill_token_threshold,sch.max_num_scheduled_tokens,sch.scheduler_config.max_num_batched_tokens=orig
        rpc('bench_configure',args=('baseline|stable',False))
