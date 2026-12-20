import json,collections,sys
from pathlib import Path as P
def load(p):
    if not p.is_file():return []
    return [json.loads(t) for t in p.read_text().splitlines() if t.endswith('}')]
def show(k):
    d={}
    for src in sorted((P('results')/k).glob('*')):
        if not src.is_dir():continue
        arm=src.name
        runs=load(src/'runs.jsonl')
        r={}
        stats=collections.Counter()
        for i in [0,1]:
            for g in ['rows','logits']:
                for z in load(src/f'{g}{i}.jsonl'):
                    if g=='rows':
                        stats.update(checks=1,err=int(not z['ok']),forecast=int(z['look']),packed=z['extra'])
                    r.setdefault((z['seq'],g,i),[]).append((z['ids'],z['weight'],z['n']) if g=='rows' else z['sha'])
                    if g=='rows':r.setdefault((z['seq'],'padding',i),[]).append(z['pad'])
        d[arm]={(x['tag'],x['rep']):{'output':x['output'],'trace':x['trace'],**{g:[r.get((x['seq'],g,i),[]) for i in (0,1)] for g in ['rows','logits','padding']}} for x in runs}
        print(k,arm,len(runs),runs[-1]['tag'] if runs else '',dict(stats))
    for arm,group in d.items():
        for name,base in [('self',group),('A',d.get('A',{}))]:
            if name=='A' and arm=='A':continue
            n=0;diff=collections.Counter()
            for (tag,rep),v in group.items():
                if name=='self' and not rep:continue
                ref=base.get((tag,rep if name=='A' else 0))
                if ref is None:continue
                n+=1
                diff.update([key for key in v if v[key]!=ref[key]])
            if n:print(' ',arm,name,n,dict(diff))
for k in ['long','short']:show(k)
