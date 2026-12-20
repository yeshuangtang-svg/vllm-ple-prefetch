"""Produce an interim or final summary. No GPU work. Only complete paired groups."""
import json,statistics as st,csv,collections
from pathlib import Path as P
def read(f):
    if not f.exists():return []
    return [json.loads(x) for x in f.read_text().splitlines() if x.endswith(('}',']'))]
for kind in ['short','long']:
    root=P(kind)
    rows=read(root/'timings.jsonl')
    io={(x['tag'],x['rep']):x for x in read(root/'io.jsonl') if x['rep']>=0 and not x['tag'].startswith('smoke')}
    if not io:continue
    data={(r['tag'],r['rep'],r['arm']):r for r in rows}
    out=[]
    for tag in sorted({k[0] for k in io}):
        for arm in (['native','guarded'] if kind=='short' else ['native']):
            for clean in [False,True]:
                pairs=[(data[t,r,'pr'],data[t,r,arm]) for (t,r),q in io.items() if t==tag and (not clean or q['clean'])]
                if not pairs:continue
                row=dict(tag=tag,arm=arm,filter='quiet_low_extra_io' if clean else 'all',n=len(pairs))
                for k in ['ms','ttft']:
                    vals=[100*(1-b[k]/a[k]) for a,b in pairs]
                    row[k+'_pr']=st.median(a[k] for a,b in pairs)
                    row[k+'_candidate']=st.median(b[k] for a,b in pairs)
                    row[k+'_median_saving_pct']=st.median(vals)
                    row[k+'_wins']=sum(v>0 for v in vals)
                row['output_match']=sum(u==v for a,b in pairs for u,v in zip(a['digests'],b['digests']))
                row['requests']=sum(len(a['digests']) for a,b in pairs)
                out.append(row)
    with (root/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader();w.writerows(out)
    print(kind,'groups',len(io),'low unrelated reads',sum(x['clean'] for x in io.values()),'finished',(root/'complete').exists())
q=read(P('fixed/quality.jsonl'))
for arm in (0,1,2):
    for stable in (False,True):
        z=[x for x in q if x['arm']==arm and x['stable']==stable]
        print('fixed',arm,stable,len(z),{k:sum(x[k] for x in z) for k in ('schedule','rows','logits','tokens')})
for r in [0,1]:
    samples=collections.defaultdict(list)
    for v in read(P(f'fixed/steps{r}.jsonl')):
        if v[1]=='cpu_ns':samples[v[0]%4].append(v[2]/1e3)
    print('rank',r,'median gather us',{k:st.median(v) for k,v in samples.items()})
active=None
for tag,op,pid,_ in read(P('locks.jsonl')):
    if op=='begin':
        assert active is None,(active,tag)
        active=(tag,pid)
    else:
        assert active==(tag,pid)
        active=None
print('lock owner',active)
