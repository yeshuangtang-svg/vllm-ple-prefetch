"""Rebuild from the exported per-trial CSV. Python 3.10+, no packages needed."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median as med
import csv,json,random,sys
L=Path(__file__).resolve().parent
def read(name):
    with (L/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(name):return json.loads((L/name).read_text(encoding='utf-8'))
def write(name,rows):
    with (L/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
plan={j['tag']:j for j in load('plan3.json')}
audit=load('v3_audit.json')
S=read('v3_summary.csv')
T=read('v3_timings.csv')
idx={(r['task'],r['mode'],int(r['rep'])):r for r in T}
assert len(T)==len(idx)==audit['formal']
done={x['task'] for x in S}
assert len(done)==sum(audit['done'].values())
assert not audit['issues'] and not audit['mismatches']
assert len(S)==sum(len(plan[t]['arms']) for t in done)
assert len(T)==sum(len(plan[t]['arms'])*plan[t]['pairs'] for t in done)
if '--preview' not in sys.argv:
    assert len(done)==len(plan)==396 and done==set(plan)
    assert all(x['state']=='passed' for x in read('recheck.csv'))
    assert load('status3.json')['status']=='completed_resident'
def ratio(a,b):return (1-float(a)/float(b))*100
def measure(t,m,b,k):
    return [ratio(idx[t,m,i][k],idx[t,b,i][k]) for i in range(plan[t]['pairs'])]
out=[]
for x in S:
    t=x['task'];m=x['arm'];j=plan[t]
    assert m in j['arms'] and x['topk']==('stable' if j.get('stable') else 'native')
    for i in range(j['pairs']):
        r=idx[t,m,i]
        assert r['topk']==x['topk'] and r['reference_ms']==idx[t,'pr',i]['ms']
        if r['same_schedule']=='True':assert r['same_token']=='True'
        else:assert j['lab']=='P29'
    if m=='pr':continue
    for b in (['pr','ordered'] if m=='partial' else ['pr']):
        v=measure(t,m,b,'ms');f=measure(t,m,b,'ttft')
        if b=='pr':
            assert abs(med(v)-float(x['saved']))<0.00051 and abs(med(f)-float(x['ttft_saved']))<0.00051
        out.append(dict(lab=j['lab'],task=t,arm=m,ref=b,topk=x['topk'],source=j['source'],budget=j['budget'],
          batch=j['batch'],length=j['length'],new=j['new'],gap=j['gap'],arrival=j.get('arrival','offline'),
          selections=x['selections'],issued=int(x['issued']),exact=int(x['exact']),partial=int(x['partial']),
          n=len(v),wins=sum(q>0 for q in v),saved=med(v),ttft_saved=med(f),matched=int(x['matched_schedule'])))
write('per_config.csv',out)
def describe(rows,ci):
    x=[a['saved'] for a in rows]
    stats=dict(configs=len(x),faster=sum(q>0 for q in x),saved_pct=med(x),ttft_saved_pct=med(a['ttft_saved'] for a in rows),
       worst_pct=min(x),best_pct=max(x),slower_over_2pct=sum(q< -2 for q in x),pair_wins=sum(a['wins'] for a in rows),pairs=sum(a['n'] for a in rows))
    if ci:
        # Exploratory bootstrap over observed configurations, not a production population.
        r=random.Random(66467)
        sample=sorted(med(r.choices(x,k=len(x))) for _ in range(4000))
        stats.update(config_boot_low=sample[99],config_boot_high=sample[3899])
    return {k:round(v,4) if isinstance(v,float) else v for k,v in stats.items()}
def collect(by):
    groups=defaultdict(list)
    for a in out:
        for q in ['all',a['topk']]:
            tag=(a['lab'],a['arm'],a['ref'],q)
            if by:
                for name in ['source','budget','arrival','partial_hit','gap','new','batch']:
                    if name=='partial_hit' and a['arm']!='partial':continue
                    value=int(a['partial']>0) if name=='partial_hit' else a[name]
                    groups[tag+(name,str(value))].append(a)
            else:groups[tag].append(a)
    results=[]
    for k,rows in sorted(groups.items()):
        record=dict(zip(['lab','arm','ref','topk','split','value'],k))
        record.update(describe(rows,not by));results.append(record)
    return results
summary=collect(False);splits=collect(True)
write('aggregate.csv',summary);write('splits.csv',splits)
print(audit)
for a in summary:
    if a['topk']=='all':
        print(*(a[f] for f in ('lab','arm','ref','configs','faster','saved_pct','ttft_saved_pct','worst_pct','slower_over_2pct','config_boot_low','config_boot_high')))
for a in splits:
    if a['topk']=='all' and ((a['arm']=='partial' and a['ref']=='ordered' and a['split']=='partial_hit') or
       (a['arm']=='stripe' and a['split']=='budget') or (a['ref']=='pr' and a['arm'] in ('stripe','partial','ordered') and a['split']=='source')):
        print(*(a[f] for f in ('lab','arm','ref','split','value','configs','faster','saved_pct','ttft_saved_pct')))
print('validation',Counter((x['same_schedule'],x['same_token']) for x in T if x['mode']!='pr' and x['task'].startswith('P29')))
