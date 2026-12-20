import math,json,collections,csv,sys,statistics as st,random
from pathlib import Path as P
from score4 import read,rows,save,aggregate,pct
med=st.median

def boot(gs):
    rng=random.Random(2893)
    v=list(gs.values())
    if not v:return (None,None)
    draws=[]
    for _ in range(3000):
        sim=[]
        for values in rng.choices(v,k=len(v)):
            sim.extend(rng.choices(values,k=len(values)))
        draws.append(med(sim))
    return round(pct(draws,.025),3),round(pct(draws,.975),3)
stats=[]; armdata=[]; tests=[]
for suite in ('paired_l','paired_s','paired_io'):
    d=rows(P(suite))
    groups=collections.defaultdict(dict)
    for (tag,rep,arm,cache),r in d.items():
        groups[tag,cache,rep][arm]=r
    for cache in (['direct'] if suite=='paired_io' else ['cold','warm']):
        for subset in ('all','clean','clean_mixed'):
            by=collections.defaultdict(list)
            for (tag,state,rep),g in groups.items():
                if state!=cache or set(g)!=set('ABCD'):continue
                assert len({r['input'] for r in g.values()})==1
                clean=all(r['extra']<=8*2**20 for r in g.values())
                mixed=all(r['mixed']>0 for r in g.values())
                if subset!='all' and not clean:continue
                if subset=='clean_mixed' and not mixed:continue
                by[tag].append(g)
            for arm in 'ABCD':
                items=[r[arm] for group in by.values() for r in group]
                if not items:continue
                armdata.append(dict(suite=suite,cache=cache,subset=subset,arm=arm,n=len(items),
                    ttft=med(r['ttft'] for r in items),ms=med(r['ms'] for r in items),
                    p95=pct([v for r in items for v in r['ttfts']],.95),
                    readMiB=med(r['read']/2**20 for r in items),peak_resident=max(r['resident'][0] if r['resident'] else 0 for r in items)))
            for pair in ('AD','BD','CD','BC','AC'):
                for metric in ('ttft','ms'):
                    def gap(g):return 100*(1-g[pair[1]][metric]/g[pair[0]][metric])
                    data={tag:[gap(g) for g in batch] for tag,batch in by.items()}
                    allv=[z for v in data.values() for z in v]
                    if not allv:continue
                    win=sum(z>0 for z in allv)
                    n=len(allv)
                    p=min(1,2*sum(math.comb(n,i) for i in range(min(win,n-win)+1))/2**n)
                    ci=boot(data)
                    stats.append(dict(suite=suite,cache=cache,subset=subset,metric=metric,pair=pair,n=n,win=win,
                        median=round(med(allv),3),lo=ci[0],hi=ci[1],p_exploratory=round(p,6),jobs=len(by)))
            if subset=='all':
                for tag,grp in by.items():
                    tests.append(dict(suite=suite,cache=cache,tag=tag,n=len(grp),
                      **{f'ttft_{a}':round(med(g[a]['ttft'] for g in grp),1) for a in 'ABCD'},
                      **{f'gain_{pair}':round(med(100*(1-g[pair[1]]['ttft']/g[pair[0]]['ttft']) for g in grp),2)
                      for pair in ('AD','BD','CD')}))
save('robust',stats);save('arms',armdata);save('scenarios',tests)
for x in stats:
    if x['subset']=='all' and x['metric']=='ttft' and x['pair'] in ['AD','BD','CD']:
        print(*[x[k] for k in ('suite','cache','pair','n','win','median','lo','hi')])
