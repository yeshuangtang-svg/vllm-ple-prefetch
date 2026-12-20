from pathlib import Path as P
import json,csv,random,statistics as st,math
from collections import defaultdict
def lines(p):
    return [json.loads(line) for line in p.read_text().splitlines()]
def pct(v,q=.95):
    return sorted(v)[math.ceil(q*len(v))-1] if v else None
def save(file,rows):
    if rows:
        with open(file,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
rng=random.Random(31415)
pairs=[]; summary=[]
med=st.median
for task in ['long','short']:
    d=P(task)
    if not (d/'complete').exists():continue
    ix={(x['tag'],x['rep']):x['clean'] for x in lines(d/'io.jsonl')}
    g=defaultdict(lambda:defaultdict(dict))
    for x in lines(d/'timings.jsonl'):
        if x['rep']>=0 and not x['tag'].startswith('smoke'):
            g[x['tag']][x['rep']][x['arm']]=x
    for tag,rows in g.items():
        for base,new in [('pr','p28'),('pr','p31'),('p28','p31')]:
            here=[]
            for rep,data in rows.items():
                a,b=data[base],data[new]
                r=dict(task=task,tag=tag,rep=rep,ref=base,arm=new,clean=ix[tag,rep],
                    ttft_pct=100*(1-b['ttft']/a['ttft']),batch_pct=100*(1-b['ms']/a['ms']),
                    ref_ttft=a['ttft'],arm_ttft=b['ttft'],ref_ms=a['ms'],arm_ms=b['ms'],
                    same_outputs=a['digests']==b['digests'])
                for prefix,t in [('ref',a),('arm',b)]:
                    w=t['workers'][0]
                    r.update({prefix+'_'+k:w[k] for k in ('steps','mixed','multi','extra','segments','reject','hit_rows')})
                    r[prefix+'_MiB']=(t['disk1'][4]-t['disk0'][4])/1048576
                pairs.append(r);here.append(r)
            v=[r['ttft_pct'] for r in here]
            boot=[med(rng.choices(v,k=len(v))) for _ in range(3000)]
            s=dict(task=task,tag=tag,ref=base,arm=new,n=len(v),wins=sum(t>0 for t in v),
                clean=sum(r['clean'] for r in here),ttft_pct=med(v),low=pct(boot,.025),high=pct(boot,.975),
                batch_pct=med(r['batch_pct'] for r in here),outputs_equal=sum(r['same_outputs'] for r in here))
            for prefix,m in [('ref',base),('arm',new)]:
                batch=[data[m] for data in rows.values()]
                for key in ('ttft','ms','MiB','steps','mixed','multi','extra','segments','reject','hit_rows'):
                    s[prefix+'_'+key]=med(r[prefix+'_'+key] for r in here)
                for field in ('ttfts','itl'):
                    s[prefix+'_'+field+'_p95']=pct([t for x in batch for t in x[field]])
            summary.append(s)
save('paired.csv',pairs);save('summary.csv',summary)
print('REPORT',len(summary),len(pairs))
