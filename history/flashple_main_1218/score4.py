"""Paired statistics; B in paired runs means the same-main buffered port only."""
import json,csv,sys,math,collections,random,statistics as st
from pathlib import Path as P
def read(p):
    if p.exists():
        for line in p.read_text().splitlines():
            if line.endswith('}'):yield json.loads(line)
med=st.median
def pct(x,q):
    x=sorted(x)
    return x[math.ceil(q*len(x))-1]
def interval(arr):
    rng=random.Random(91218)
    boots=[med(rng.choices(arr,k=len(arr))) for _ in range(3000)]
    return pct(boots,.025),pct(boots,.975)
def save(name,rows):
    if rows:
        with open(name+'.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
def rows(root):
    proof={(x['tag'],x['rep'],x['arm'],x['cache']):x for x in read(root/'proof.jsonl')}
    d={}
    for x in read(root/'timings.jsonl'):
        if x['rep']<0:continue
        k=x['tag'],x['rep'],x['arm'],x['cache']
        assert k not in d
        if root.name.startswith('paired') and k not in proof:continue
        x.update(mixed=proof.get(k,{}).get('mixed',-1),steps=proof.get(k,{}).get('steps',-1))
        d[k]=x
    return d
def aggregate(ds,label):
    out=[];groups=collections.defaultdict(list)
    for (tag,rep,arm,cache),r in ds.items():groups[tag,cache,arm].append(r)
    for (tag,cache,arm),rr in sorted(groups.items()):
        tail=[t for r in rr for t in r['ttfts']]
        gaps=[i for r in rr for obj in r['responses'] for i in obj['itl']]
        out.append(dict(set=label,tag=tag,cache=cache,arm=arm,n=len(rr),
                   ttft=med(r['ttft'] for r in rr),p95=pct(tail,.95),itl95=pct(gaps,.95) if gaps else None,
                   ms=med(r['ms'] for r in rr),read_mib=med(r['read'] for r in rr)/2**20,
                   dirty=sum(r['extra']>8*2**20 for r in rr),
                   mixed=sum(r['mixed']>0 for r in rr)))
    return out
def paired(ds,label):
    indexed=collections.defaultdict(dict)
    for (tag,rep,arm,state),r in ds.items():indexed[tag,state,rep][arm]=r
    summaries=[];pairs=[]
    for (tag,state,rep),g in indexed.items():
        if set(g)!=set("ABCD"):continue
        assert len({x['input'] for x in g.values()})==1
        for ref,arm in ['AD','BD','CD','AC','AB']:
            a=g[ref];b=g[arm]
            p=dict(tag=tag,state=state,rep=rep,pair=ref+arm,clean=max(a['extra'],b['extra'])<=8*2**20,
                   both_mixed=min(a['mixed'],b['mixed'])>0,
                   matched=sum(x['digest']==y['digest'] for x,y in zip(a['responses'],b['responses'])),
                   total=len(a['responses']))
            for k in ['ttft','ms']:
                p[k]=100*(1-b[k]/a[k])
            pairs.append(p)
    save(label+'_pairs',pairs)
    for key in ('ttft','ms'):
        for filt in ['all','clean','clean_mixed']:
            g=collections.defaultdict(list)
            for p in pairs:
                if filt!='all' and not p['clean']:continue
                if filt=='clean_mixed' and not p['both_mixed']:continue
                for tag in (p['tag'],'ALL'):
                    g[tag,p['state'],p['pair']].append(p[key])
            for (tag,state,comp),arr in sorted(g.items()):
                lo,hi=interval(arr)
                summaries.append(dict(label=label,metric=key,subset=filt,tag=tag,cache=state,pair=comp,
                       median=med(arr),lo=lo,hi=hi,faster=sum(x>0 for x in arr),n=len(arr)))
                if key=='ttft' and filt=='all' and tag=='ALL' and comp in ('AD','BD','CD'):
                    print(label,state,comp,round(med(arr),2),[round(lo,2),round(hi,2)],sum(x>0 for x in arr),len(arr))
    return summaries
if __name__=='__main__':
    summary=[];tables=[]
    for lab in ['paired_l','paired_s']+sys.argv[1:]:
        ds=rows(P(lab));summary+=paired(ds,lab);tables+=aggregate(ds,lab)
    for arm in ['A','B','C','D','Bdirect']:
        ds=rows(P('native_'+arm));tables+=aggregate(ds,'native')
    save('paired_stats',summary);save('http_raw_summary',tables)
