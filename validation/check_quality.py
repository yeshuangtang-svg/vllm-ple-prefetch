"""Check the deterministic-QSA controls on the two candidate trees."""
from pathlib import Path
import csv, math, json, sys
root=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
def diagnostics(folder, expected):
    with (folder/'stable-summary.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['variant']=='p28']
    assert sum(int(r['n']) for r in rows)==expected
    for r in rows:
        assert int(r['nan'])==0 and r['first']==r['exact']==r['n']
        assert int(r['steps'])>0 and r['steps']==r['ids']==r['rows']
        assert int(r['log_steps'])>0 and r['log_steps']==r['logits']
        key=r['case']
        base,candidate=folder/'stable_base',folder/'stable_p28'
        a,b=[json.loads((d/(key+'.json')).read_bytes()) for d in (base,candidate)]
        assert len(a)==len(b)==int(r['n'])
        assert [x['tokens'] for x in a]==[x['tokens'] for x in b]
        for ext,field in [('rows','steps'),('logits','log_steps')]:
            total=0
            for rank in (0,1):
                file=f'{key}.{rank}.{ext}.jsonl'
                x,y=[[json.loads(l) for l in (d/file).read_bytes().splitlines()] for d in (base,candidate)]
                assert x and len(x)==len(y)
                if ext=='logits':
                    assert all(i['sha']==j['sha'] and i['n']==j['n'] and i['nan']==j['nan']==0 for i,j in zip(x,y))
                else:
                    assert x==y
                total+=len(x)
            assert total==int(r[field])
    print(folder,expected,'continuations,',sum(int(r['steps']) for r in rows),'host rows,',sum(int(r['log_steps']) for r in rows),'logit hashes')
diagnostics(root,11)
if (root/'cross').exists():
    diagnostics(root/'cross',25)
if (root/'ordered').exists():
    diagnostics(root/'ordered',14)
sets=[]
for name in ('base','p28'):
    data=[json.loads(line) for line in (root/f'real_{name}'/'scores.jsonl').read_bytes().splitlines()]
    assert len(data)==18 and len({r['sha'] for r in data})==18
    count=sum(r['n'] for r in data)
    assert count==76782
    nll=math.fsum(r['sum_nll'] for r in data)/count
    print(name,count,'NLL',nll,'PPL',math.exp(nll))
    sets.append(data)
for x,y in zip(*sets):
    assert all(x[k]==y[k] for k in ('case','sha','n','digest','generated','sum_nll'))
print('Identical 18/18 NLL digests and continuations')
