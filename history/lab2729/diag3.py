import json,collections,csv
from pathlib import Path
L=Path(__file__).resolve().parent
for j in json.loads((L/'plan3.json').read_text())[:3]:
    d=L/'runs'/j['tag']
    print(j['tag'], (d/'ok').exists(),(d/'progress').read_text() if (d/'progress').exists() else '-')
    if (d/'error').exists():print((d/'error').read_text()[-600:])
    if not (d/'raw.jsonl').exists():continue
    rows=[json.loads(x) for x in (d/'raw.jsonl').read_text().splitlines() if x.endswith('}')]
    refs={x['rep']:x for x in rows if x['mode']=='pr'}
    if -3 not in refs:continue
    for r in rows:
        if r['rep']!=-3:continue
        w=r['workers'][0]
        a=w['audit']
        b=refs[-3]['workers'][0]['audit']
        def diff(k):return [i for i,(x,y) in enumerate(zip(a,b)) if x[k]!=y[k]]
        print(r['mode'],len(a),'checked', [t['shadow'] for t in r['workers']], 'qsa',w['qsa_calls'],'same_trace',r['same_schedule'],'same_token',r['same_output'],'live',diff('data')[:10],'ids',diff('ids')[:10],'pad',[(i,a[i]['live'],a[i]['total']) for i in diff('pad_data')][:10])
    cases=[r for r in rows if r['rep']>=0 and r['rep'] in refs and r['mode']!='pr' and r['trace']==refs[r['rep']]['trace']]
    print('formal matching',len(cases),'mismatch',sum(r['digest']!=refs[r['rep']]['digest'] for r in cases))
