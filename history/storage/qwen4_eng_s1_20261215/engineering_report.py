"""Matched statistics from validated completions only; speed gains as % time saved."""
from pathlib import Path
from statistics import median
import json,csv,os,itertools
os.chdir(Path(__file__).resolve().parent)
groups={}
pairs=[]
for family,pattern in [('P','ple_*'),('W','control_*'),('Q','bench_*'),('Pnext','fast_*'),('Qnext','tile_*')]:
 for p in sorted(Path().glob(pattern+'.done')):
    rows=[json.loads(s) for s in p.with_suffix('.jsonl').read_text().splitlines()]
    checks={(r['doc'],r['mode']):r for r in rows if r['rep']==-3}
    tests={(r['doc'],r['rep'],r['mode']):r for r in rows if r['rep']>=0}
    for (doc,rep,m),r in tests.items():
        refs={'P':['pr66941'],'W':['pr66941','window1'],'Q':['stock','stable'],'Pnext':['pr66941','window1','compact'],'Qnext':['stock' if 'stock' in m else 'stable']}[family]
        for ref in refs:
            if ref==m:continue
            b=tests[doc,rep,ref]
            test=checks[doc,m]
            chk=checks[doc,'stable' if family.startswith('Q') else 'pr66464']
            pairs.append(dict(family=family,case=p.stem,doc=doc,rep=rep,mode=m,ref=ref,ms=r['ms'],ref_ms=b['ms'],saved_pct=100*(1-r['ms']/b['ms']),ttft_ms=median(r['ttft'].values()),equal_token=r['tokens']==chk['tokens'],equal_hash=test.get('hash_match',True),kl=test.get('kl',0),wait_ms=max(w['wait_ms'] for w in r['workers'])))
            groups.setdefault((family,m,ref),[]).append(pairs[-1])
def write(name,rows):
 if not rows:return
 f=Path(name+'.tmp')
 with f.open('w',newline='') as stream:
    wr=csv.DictWriter(stream,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 f.replace(name)
summary=[]
for (family,m,ref),a in sorted(groups.items()):
    g=[r['saved_pct'] for r in a]
    docs={(r['case'],r['doc']):r for r in a}
    cases={r['case'] for r in a}
    med=[median(r['saved_pct'] for r in a if r['case']==case) for case in cases]
    summary.append(dict(family=family,mode=m,ref=ref,cases=len(cases),paired_pct=round(median(g),3),min_case=round(min(med),3),max_case=round(max(med),3),wins=sum(x>0 for x in g),pairs=len(a),equal_tokens=sum(r['equal_token'] for r in a),equal_hash=sum(r['equal_hash'] for r in docs.values()),checks=len(docs),max_kl=round(max(r['kl'] for r in a),7)))
write('engineering_pairs.csv',pairs)
write('engineering_summary.csv',summary)
