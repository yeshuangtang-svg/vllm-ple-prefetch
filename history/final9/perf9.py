import math,statistics as st,csv,json,random,itertools,collections,sys
from pathlib import Path as P
med=st.median
def quant(a,p):
    a=sorted(a);i=(len(a)-1)*p
    return a[int(i)]+(a[math.ceil(i)]-a[int(i)])*(i-int(i))
def save(name,a):
    if not a:return
    with open(name+'.csv','w',newline='') as out:
        w=csv.DictWriter(out,list(a[0]))
        w.writeheader();w.writerows(a)
def groups(items,labels):
    d=collections.defaultdict(list)
    for r in items:d[tuple(r[x] for x in labels)].append(r)
    return sorted(d.items())
def lines(f):return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
data=[]; lookup={};stats=[]
for path in sorted(P('.').glob('r[12]_*_*/complete')):
    d=path.parent
    block,kind,arm=d.name.split('_')
    meta=lines(d/'nvml.jsonl') if (d/'nvml.jsonl').exists() else []
    rows=lines(d/'timings.jsonl')
    jobs=json.loads((d/'jobs.json').read_text())
    for x in rows:
        if x['rep']<0:continue
        rep=x['rep']+(5 if block=='r2' else 0)
        j=jobs[x['tag']]
        r=x['responses']
        assert len(r)==j['batch'] and x['arm']==arm
        sam=[z for z in meta if x['io0'][0]-.2<=z[0]<=x['io1'][0]+.2]
        other=max((p[1] for z in sam for p in z[1:]),default=-1)
        own=max((p[0] for z in sam for p in z[1:]),default=-1)
        extra=x['extra']/2**20
        read=x['read']/2**20
        key=(kind,x['tag'],x['cache'],rep)
        assert (*key,arm) not in lookup
        rec=dict(kind=kind,tag=x['tag'],cache=x['cache'],rep=rep,block=block,arm=arm,n=j['batch'],prompt=x['tokens'],output=j['new'],input_hash=x['input'],ttft=x['ttft'],batch=x['ms'],read=read,extra=extra,other_gpu_mib=other,own_peak_mib=own,clean=other==0 and abs(extra)<=8,ttft95=quant(x['ttfts'],.95),tpot=med([st.mean(y['itl']) for y in r]),clock_mhz=med([p[3] for z in sam for p in z[1:]]) if sam else None)
        stats.append(rec)
        rec=dict(rec,digest=[y['digest'] for y in r],tt=x['ttfts'],first=[round((y['first']-y['start'])*1000,5) for y in r])
        data.append(rec);lookup[(*key,arm)]=rec
save('trials',stats)
tables=[]
for labels in [('kind','cache','arm'),('kind','cache','arm','tag')]:
    for key,arr in groups(data,labels):
        req=[v for x in arr for v in x['tt']]
        tables.append(dict(scope='all' if len(key)==3 else key[3],kind=key[0],cache=key[1],arm=key[2],n=len(arr),clean=sum(x['clean'] for x in arr),reqs=len(req),median_batch_ttft=med(x['ttft'] for x in arr),p50=med(req),p95=quant(req,.95),batch_ms=med(x['batch'] for x in arr),tpot=med(x['tpot'] for x in arr),read_mib=med(x['read'] for x in arr),peak_mib=max(x['own_peak_mib'] for x in arr),total_tokens_per_sec=sum(x['prompt']+x['n']*x['output'] for x in arr)*1e3/sum(x['batch'] for x in arr)))
save('metrics',tables)
pairs=[]
for (*key,arm),t in lookup.items():
    for control,ref_cache in {'P':[('A','cold'),('A','warm'),('Bdirect','direct'),('C','direct'),('F','cold'),('F','warm')],'F':[('A',key[2])],'C':[('Bdirect','direct')],'Bdirect':[('A','cold'),('A','warm')],'A':[]}[arm]:
        ref_key=(*key[:2],ref_cache,key[3],control)
        if ref_key not in lookup:continue
        base=lookup[ref_key]
        assert base['input_hash']==t['input_hash'] and base['n']==t['n']
        obj=dict(kind=key[0],tag=key[1],cache=ref_cache,rep=key[3],arm=arm,control=control,clean=base['clean'] and t['clean'],n=t['n'],same=sum(x==y for x,y in zip(t['digest'],base['digest'])),base_ms=base['ttft'],target_ms=t['ttft'])
        for metric in ('ttft','batch','tpot','ttft95','read'):
            obj[metric]=(1-t[metric]/base[metric])*100 if base[metric] else None
        pairs.append(obj)
save('pairs',pairs)
def ci(arr):
    rng=random.Random(3103)
    gs=[g for k,g in groups(arr,['tag'])]
    m=[]
    for _ in range(2500):
        sample=[r['ttft'] for g in rng.choices(gs,k=len(gs)) for r in rng.choices(g,k=len(g))]
        m.append(med(sample))
    return quant(m,.025),quant(m,.975)
s=[]
for row in pairs:
    row['scope_group']='single' if row['n']==1 else 'mixed'
for labels in [('kind','cache','arm','control','scope_group'),('kind','cache','arm','control'),('kind','cache','arm','control','tag')]:
    for key,a in groups(pairs,labels):
        for subset in ('all','clean','r1','r2'):
            if subset=='clean':arr=[x for x in a if x['clean']]
            elif subset in ('r1','r2'):arr=[x for x in a if (x['rep']<5)==(subset=='r1')]
            else:arr=a
            if not arr:continue
            lo,hi=ci(arr) if subset in ('clean','all') and len(key)==4 else ('','')
            obj=dict(scope='all' if len(key)==4 else key[4],subset=subset,kind=key[0],cache=key[1],arm=key[2],control=key[3],n=len(arr),wins=sum(x['ttft']>0 for x in arr),ttft=med(x['ttft'] for x in arr),lo=lo,hi=hi,batch=med(x['batch'] for x in arr),tpot=med(x['tpot'] for x in arr),read=med([x['read'] for x in arr if x['read'] is not None] or [0]) if all(x['read'] is not None for x in arr) else None,same=sum(x['same'] for x in arr),reqs=sum(x['n'] for x in arr))
            s.append(obj)
            if subset in ('clean','all') and len(key)==4 and key[2]=='P':
                print(*key,subset,obj['wins'],len(arr),*[round(obj[m],2) for m in ('ttft','lo','hi','batch','tpot')],obj['same'],obj['reqs'])
save('savings',s)
print('TOTAL',len(stats),sum(x['n'] for x in stats),'CLEAN',sum(x['clean'] for x in stats))
