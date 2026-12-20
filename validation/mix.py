import os,sys,threading,concurrent.futures as cf,time,json,random,fcntl
from pathlib import Path
from bench import run,tokens
arm,b=sys.argv[1:]
peer={"pr":"port","port":"pr","async":"packed","packed":"async"}[arm]
def tag(a):return a+'-'+b
def wait(s):
    for _ in range(900):
        if Path(s).exists():return
        time.sleep(1)
    raise TimeoutError(s)
wait(tag(peer)+'.ready')
cases={'32k':[32768],'128k':[131072],'mix2':[2048,16384],'mix4':[512,2048,4096,16384],'mix8':[512,1024,2048,4096]*2}
seq={key:[tokens(n,34322+(n==131072)+17*i) for i,n in enumerate(ns)] for key,ns in cases.items()}
lock=open('nvme.lock','a')
with open(tag(arm)+'.jsonl','x') as out:
    for rep in range(-2,5):
        keys=list(cases)
        random.Random(19+rep+int(b)*11).shuffle(keys)
        for j,key in enumerate(keys):
            suffix=f'.{rep}.{key}.done'
            if (arm in ('pr','async')) == bool((rep+j+int(b))%2):
                wait(tag(peer)+suffix)
            with cf.ThreadPoolExecutor(len(seq[key])) as pool:
                bar=threading.Barrier(len(seq[key]))
                def single(x):
                    bar.wait(timeout=15)
                    return run(x)
                fcntl.flock(lock,fcntl.LOCK_EX)
                t=time.time()
                data=list(pool.map(single,seq[key]))
                end=time.time()
                fcntl.flock(lock,fcntl.LOCK_UN)
            print(json.dumps(dict(arm=arm,block=int(b),pair=os.environ['CUDA_VISIBLE_DEVICES'],case=key,lengths=cases[key],rep=rep,start=t,end=end,ttft=[x[0] for x in data],tokens=[x[1] for x in data])),file=out,flush=True)
            Path(tag(arm)+suffix).touch()
            wait(tag(peer)+suffix)
