"""Real vllm serve with measurement-only selector on main, no graph recapture."""
import srv4 as s,sys,time,os,json,struct,mmap,fcntl,itertools
from pathlib import Path as P
from cases31 import plan,fixed
D=P.cwd()
s.tree=lambda arm:D/'direct'
kind,label,N,*tags=sys.argv[1:]
s.T=D/label
ctl=D/(label+'.ctl')
with ctl.open('xb') as f:f.write(bytes(16384))
os.environ['LAB_PAGE']=str(ctl)
with ctl.open('r+b') as f:page=mmap.mmap(f.fileno(),0)
s.kind=kind
with open(s.U/'accept_p28_1217/nvme2n1.lock','a') as lk:
    fcntl.flock(lk,fcntl.LOCK_EX)
    p,s.url=s.server(kind,'D')
try:
    s.pids=s.workers(p.pid)
    print('WORKERS',s.pids,flush=True)
    assert len(s.pids)==2
    jobs=[j for j in plan(kind) if j['tag'] in tags]
    assert len(jobs)==len(tags)
    idx=0
    for j in jobs:
        for rep in range(-2,int(N)):
            with open(s.U/'accept_p28_1217/nvme2n1.lock','a') as lk:
                fcntl.flock(lk,fcntl.LOCK_EX)
                order=['ABDC','BCAD','CDBA','DACB'][(rep+2)%4]
                for arm in order:
                    s.arm=arm;idx+=1
                    struct.pack_into('<QQ',page,0,'ABCD'.index(arm),idx)
                    for state in ['direct']:
                        idx+=1
                        struct.pack_into('<QQ',page,0,'ABCD'.index(arm),idx)
                        page[24]=int(rep==-2)
                        struct.pack_into('<QQ',page,128,0,0)
                        s.trial(j,rep,state)
                        count=struct.unpack_from('<QQ',page,128)
                        checks=[struct.unpack_from('<5Q',page,k*4096) for k in [1,2]]
                        assert checks[0]==checks[1] and checks[0][0]==idx and checks[0][-1]=='ABCD'.index(arm),checks
                        assert checks[0][3]==sum(map(len,fixed(j)[0]))+j['batch']*(j['new']-1),checks
                        if rep==-2:assert count==(checks[0][1],)*2,(checks,count)
                        with (s.T/'proof.jsonl').open('a') as f:
                            print(json.dumps(dict(checked=count,seq=idx,arm=arm,tag=j['tag'],rep=rep,cache=state,steps=checks[0][1],mixed=checks[0][2],tokens=checks[0][3])),file=f)
            time.sleep(.2)
    (s.T/'complete').touch()
finally:
    if p.poll() is None:
        p.terminate()
        try:p.wait(timeout=70)
        except s.sp.TimeoutExpired:p.kill();p.wait()
