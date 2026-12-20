"""Offline reproduction from a locally extracted result archive. Python 3.10+, no GPU."""
import hashlib,json,subprocess as sp,sys
from pathlib import Path as P
for line in P('SHA256SUMS').read_text().splitlines():
    digest,name=line.split('  ',1)
    assert hashlib.sha256(P(name).read_bytes()).hexdigest()==digest,name
print('Checksums OK')
from compare4 import parse
for k,num in [('long',24),('short',12)]:
    d={arm:parse(P('results')/k/arm) for arm in 'ABCDE'}
    assert len(d['A'])==num
    for arm in 'CDE':
        assert all(r['coverage'] and r['probed'] and all(r[m]==d['A'][key][m] for m in ['input','trace','admission','rows','logits','output']) for key,r in d[arm].items())
        assert d[arm].keys()==d['A'].keys()
    print('Same main:',k,len(d['A']),'runs checked across ACDE')
for name,num in [('paired_l',240),('paired_s',480),('paired_io',120)]:
    raw=list(map(json.loads,(P(name)/'timings.jsonl').read_text().splitlines()))
    p=list(map(json.loads,(P(name)/'proof.jsonl').read_text().splitlines()))
    assert len(raw)==len(p)==num
    assert all(all(x[k]==y[k] for k in ('tag','cache','arm','rep')) for x,y in zip(raw,p))
    if name=='paired_io':assert all(z['checked']==[z['steps']]*2 for z in p if z['rep']==-2)
    print(name,'timed calls',sum(z['rep']>=0 for z in p))
if '--recompute' not in sys.argv:sys.exit(0)
sp.run([sys.executable,'score4.py','paired_io'],check=True)
sp.run([sys.executable,'final4.py'],check=True)
