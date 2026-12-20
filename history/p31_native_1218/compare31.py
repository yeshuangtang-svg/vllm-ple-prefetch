import collections as c,json,csv,sys
from pathlib import Path as P

def read(path):
    if path.exists():
        for line in path.read_text().splitlines():yield json.loads(line)

def parse(root):
    assert (root/'complete').exists()
    rows=c.defaultdict(list);lg=c.defaultdict(list);qsa=c.Counter()
    for rank in range(2):
        for item in read(root/f'rows{rank}.jsonl'):
            seq=item.pop('seq')
            rows[seq,rank].append(item)
        for item in read(root/f'logits{rank}.jsonl'):
            seq=item.pop('seq')
            lg[seq,rank].append(item)
        qsa_file=root/f'qsa{rank}'
        if qsa_file.exists():
            qsa.update((int(x),rank) for x in qsa_file.read_text().splitlines())
    data={}
    for r in read(root/'runs.jsonl'):
        seq=r['seq']
        rec=[rows[seq,k] for k in range(2)]
        r['extra']=sum(t['extra'] for t in rec[0])
        r['coverage']=all(len(z)==len(r['trace'])>0 and all(t['ok'] and t['direct'] for t in z) for z in rec)
        r['rows']=[[(t['ids'],t['weight'],t['n']) for t in z] for z in rec]
        r['logits']=[lg[seq,k] for k in range(2)]
        r['probed']=any(r['logits']) and all(t['nan']==0 and bool(t['top']) for z in r['logits'] for t in z)
        r['qsa']=min(qsa[seq,k] for k in range(2))
        data[r['tag'],r['rep']]=r
    return data

def first(a,b):
    for i,(x,y) in enumerate(zip(a,b),1):
        if x!=y:return i
    return 1+min(len(a),len(b)) if len(a)!=len(b) else 0

def main(kind):
    root=P('results')/kind
    d={k:parse(root/k) for k in ('pr','p28','native')}
    assert set(d['pr'])==set(d['native'])==set(d['p28'])
    assert len(d['pr'])==(24 if kind=='long' else 64)
    rows=[]
    for (tag,rep),base in d['pr'].items():
        todo=[('pr',base,'p28',d['p28'][tag,rep]),('pr',base,'native',d['native'][tag,rep]),
              ('p28',d['p28'][tag,rep],'native',d['native'][tag,rep])]
        if rep:
            todo+=[(arm,table[tag,0],arm,table[tag,1]) for arm,table in d.items()]
        for ref,a,arm,b in todo:
            eq={k:a[k]==b[k] for k in ['input','admission','trace','output','rows','logits']}
            valid=all(z['coverage'] and z['probed'] for z in (a,b))
            if kind=='long':
                valid=valid and min(a['qsa'],b['qsa'])>0
            failstep={k+'_first':min((t for x,y in zip(a[k],b[k]) if (t:=first(x,y))),default=0) for k in ['rows','logits']}
            rows.append(dict(tag=tag,rep=rep,ref=ref,arm=arm,valid=valid,passed=valid and all(eq.values()),
                             **eq,**failstep,extra=b['extra'],stable_calls=b['qsa'],
                             logits_calls=sum(map(len,b['logits'])),row_checks=sum(map(len,b['rows']))))
    with (root/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
    extra=sum(r['extra'] for r in d['native'].values())
    summary=dict(kind=kind,passed=sum(t['passed'] for t in rows),total=len(rows),extra=extra,
                 first_failure=next((r for r in rows if not r['passed']),None))
    print('VERDICT',summary,flush=True)
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    if not extra or not all(t['passed'] for t in rows):sys.exit(1)

if __name__=='__main__':main(sys.argv[1])
