import random,hashlib,json,itertools,os
from pathlib import Path as P
U=P(os.environ['U'])
def sha(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def inputs(j):
    rng=random.Random(j['seed'])
    corpus=json.loads((U.parent/'qwen4_pq_s1_20261215/unseen.json').read_bytes())
    ts=[]
    for i in range(j['batch']):
        n=j['lens'][i] if 'lens' in j else j['length'] if i%2==0 or j['equal'] else j['length']//2
        if j['source']=='doc':
            pos=2173+2399*(i//4)+j['seed']%91
            ids=corpus[(i%4)*3+2]['ids'][pos:pos+n]
        else:ids=[rng.randrange(200,20000) for _ in range(n)]
        assert len(ids)==n and n+j['new']<=131104
        ts.append(ids)
    if j.get('shared'):
        for t in ts:t[:256]=ts[0][:256]
    return ts
def delays(j):
    n=j['batch'];r=random.Random(j['seed']+7)
    if 'arr_ms' in j:return [d/1000 for d in j['arr_ms']]
    if j['arrival']=='burst':return [0.]*n
    if j['arrival']=='waves':return [0. if i<n//2 else .120 for i in range(n)]
    if j['arrival']=='paced':return [i*.055 for i in range(n)]
    return list(itertools.accumulate([0.]+[r.expovariate(25) for _ in range(n-1)]))

def plan(kind):
    hist=U/'p31_1217'/kind/'plan.json'
    jobs=[j for j in json.loads(hist.read_text()) if not j['tag'].startswith('smoke')]
    assert len(jobs)==(10 if kind=='long' else 30)
    if kind=='long':
        large=next(j for j in json.loads((U/'closeout_p28_1217/plan.json').read_text()) if j['tag']=='long02')
        jobs.append(next(j for j in json.loads((U/'closeout_p28_1217/plan.json').read_text()) if j['tag']=='long00'))
        jobs.append(dict(large,source='random',new=8,equal=True,arrival='burst'))
        jobs.insert(0,dict(tag='check9k',length=9216,batch=1,seed=31415,new=8,source='random',arrival='burst',equal=True))
    else:
        for n in [512,513]:
            jobs.append(dict(tag='edge'+str(n),length=n,batch=4,seed=31415,new=4,source='random',arrival='burst',equal=True))
    return jobs
def fixed(j):
    ts=inputs(j)
    h=sha(ts)
    if j.get('sha256'):assert h==j['sha256'],j['tag']
    # Same admission *step* across arms rather than noisy wall-clock arrivals.
    offsets=delays(j)
    scale=.17 if 'lens' in j else .06
    steps=[min(5,int(x/scale+.5)) for x in offsets]
    if j['arrival']=='waves':steps=[int(x>0) for x in offsets]
    assert steps==sorted(steps) and not steps[0]
    return ts,h,steps
if __name__=='__main__':
    for kind in ['long','short']:
        for j in plan(kind):fixed(j)
        print(kind,len(plan(kind)),'inputs verified')
