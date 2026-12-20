from pathlib import Path as P
import os,sys,json,time,random,traceback,statistics as st
U=P(os.environ['U'])
D=P.cwd()/'adapt2'
D.mkdir(exist_ok=True)
def choose(ts,budget,chunk):
    # Only the current admission cohort is visible. Limit each rank's lookahead.
    n=sum(map(len,ts))
    if len(ts)<2 or n>16384 or n<2*budget or budget>1024:return 'pr'
    if sum(min(len(x),chunk) for x in ts)<=0:return 'pr'
    return 'stripe'
def choose2(ts,budget,chunk):
    n=sum(map(len,ts))
    if len(ts)<2 or n>16384:return 'pr'
    if len(ts)==2 and min(map(len,ts))>=384 and max(map(len,ts))<=2048:
        return 'stripe'
    if budget>1024 or n<=budget:return 'pr'
    if len(ts)>4 and all(t[:128]==ts[0][:128] for t in ts):return 'ahead'
    return 'stripe'
def plan():
    def job(i,b,bud,l,g,src,share,out):
        return dict(tag=f'policy{i:03}',lab='P27',length=l,batch=b,budget=bud,chunk=min(512,bud//2),
            gap=g,new=out,share=share,source=src,seed=1961234+i,arms=['pr','auto','adaptive','v2'],pairs=12)
    rows=[]
    for b,l,g,src,share,out in [(2,960,0,'doc',0,8),(4,1440,0,'random',.25,1),
        (2,1680,0,'random',.5,8),(8,992,0,'doc',.25,1),(2,1328,0,'random',0,16)]:
        for bud in [1024,2048,512,4096]:
            rows.append(job(len(rows),b,bud,l,g,src,share,out))
    return rows
def main():
    import vllm
    import lab2729.runner as r
    print('IMPORT',vllm.__file__,flush=True)
    os.chdir(U)
    r.L=D
    src=(U/'lab2729/runner.py').read_text()
    src=src.replace("rpc('begin',dict(mode=mode,", "rpc('begin',dict(mode=('auto' if mode in ('adaptive','v2') else mode),")
    src=src.replace("if choice=='auto':choice=policy(cohort,budget,c)", "if choice=='auto':choice=policy(cohort,budget,c)\n                        elif choice=='adaptive':choice=choose(cohort,budget,c)\n                        elif choice=='v2':choice=choose2(cohort,budget,c)")
    assert "elif choice=='adaptive'" in src
    ns=dict(__file__=str(U/'lab2729/runner.py'),choose=choose,choose2=choose2)
    exec(compile(src,'runner_adapt.py','exec'),ns);ns['L']=D
    (D/'runner_adapt.py').write_text(src)
    corpus=json.loads((U.parent/'qwen4_pq_s1_20261215/unseen.json').read_bytes())
    base=ns['make']
    def make(j):
        if j['source']!='doc':return base(j)
        ls=[j['length'] if i%2==0 else j['length']//2 for i in range(j['batch'])]
        seq=[]
        for i,n in enumerate(ls):
            ids=corpus[(i%4)*3+2]['ids'];start=150+(i//4)*5600+(j['seed']%173)
            seq.append(ids[start:start+n])
        assert list(map(len,seq))==ls
        c=int(min(ls)*j['share'])
        return [seq[0][:c]+s[c:] for s in seq]
    ns['make']=make
    jobs=plan()
    (D/'plan.json').write_text(json.dumps(jobs,indent=1))
    for j in jobs:make(j)
    settings=json.loads((U/'settings.json').read_bytes())
    llm=vllm.LLM(**settings)
    for j in [dict(jobs[0],tag='smoke',pairs=1)]+jobs:
        d=D/'runs'/j['tag']
        if (d/'ok').exists():continue
        assert not d.exists(),d
        print('START',j['tag'],time.strftime('%T'),flush=True)
        ns['run'](llm,dict(task=j))
        data=[json.loads(l) for l in (d/'raw.jsonl').read_text().splitlines()]
        assert all(x['same_output'] and x['same_schedule'] for x in data)
        rr={(x['rep'],x['mode']):x for x in data}
        print('PASS',j['tag'],rr[0,'v2']['choice'],{m:round(st.median(100*(1-rr[i,m]['ms']/rr[i,'pr']['ms']) for i in range(j['pairs'])),3) for m in j['arms']},flush=True)
    (D/'complete').touch()
if __name__=='__main__':main()
