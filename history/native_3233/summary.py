"""Run after completion from the experiment directory. No warmups in CSV."""
import csv,json,math
from statistics import median
from pathlib import Path
for arm in ['p27','p28']:
    root=Path(arm)
    if not (root/'complete').exists():
        print(arm,'incomplete')
        continue
    trials={}
    for line in (root/'timings.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['rep']<0 or not r['tag'].startswith('serve'):continue
        key=r['tag'],r['rep'],r['arm']
        assert key not in trials
        trials[key]=r
    jobs=json.loads((root/'plan.json').read_text())
    table=[]
    for j in jobs:
        tag=j['tag']
        if not tag.startswith('serve'):continue
        ab=[(trials[tag,i,'pr'],trials[tag,i,arm]) for i in range(j['pairs'])]
        def saving(k):return [100*(1-b[k]/a[k]) for a,b in ab]
        row=dict(tag=tag,n=len(ab),arrival=j['arrival'],batch=j['batch'],length=j['length'],
                 paired_batch_saving_pct=median(saving('ms')),paired_ttft_saving_pct=median(saving('ttft')),
                 batch_wins=sum(t>0 for t in saving('ms')),ttft_wins=sum(t>0 for t in saving('ttft')),
                 used_trials=sum(b['workers'][0]['hit_rows']>0 for _,b in ab),
                 output_digest_matches=sum(x==y for a,b in ab for x,y in zip(a['digests'],b['digests'])),
                 output_count=len(ab)*j['batch'])
        for col,name in enumerate(['pr',arm]):
            rows=[x[col] for x in ab]
            row[name+'_batch_ms']=median(x['ms'] for x in rows)
            for metric in ['ttfts','itl']:
                vals=sorted(t for x in rows for t in x[metric])
                if vals:
                    row[name+'_'+metric+'_p50_ms']=median(vals)
                    row[name+'_'+metric+'_p95_ms']=vals[math.ceil(.95*len(vals))-1]
        table.append(row)
    assert len(trials)==2*sum(x['n'] for x in table)
    with (root/'per_config.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(arm,len(table),'cases',len(trials)//2,'pairs')
