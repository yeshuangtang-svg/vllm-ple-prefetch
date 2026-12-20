"""Recompute paired aggregate metrics from completed engine trials only."""
import csv,glob,json,statistics as stats
from pathlib import Path
def summarize(path):
    rows=[json.loads(s) for s in path.with_suffix('.jsonl').read_text().splitlines()]
    out=[]
    ref='stock' if path.name.startswith('bench') else 'pr66941'
    samples=[r for r in rows if r['rep']>=0]
    anchor={(x['doc'],x['rep']):x for x in samples if x['mode']==ref}
    gold={r['doc']:r['tokens'] for r in rows if r['rep']==-3 and r['mode'] in ('stable','pr66464')}
    for mode in sorted(set(r['mode'] for r in samples)):
        sel=[x for x in samples if x['mode']==mode]
        assert len(sel)==len(anchor)==10*len(gold)
        checks=[r for r in rows if r['rep']==-3 and r['mode']==mode]
        gains=[100*(1-x['ms']/anchor[x['doc'],x['rep']]['ms']) for x in sel]
        yield dict(case=path.stem,mode=mode,reference=ref,median_ms=round(stats.median(x['ms'] for x in sel),3),
            saved_pct=round(stats.median(gains),3),wins=sum(g>0 for g in gains),pairs=len(gains),
            mismatch_vs_stable=sum(x['tokens']!=gold[x['doc']] for x in sel),
            exact=sum(x.get('hash_match',True) for x in checks),checks=len(checks),
            max_kl=round(max(x.get('kl',0) for x in checks),7),failed_kl=sum(x.get('kl',0)>0.001 for x in checks))
if __name__=='__main__':
    results=[r for p in sorted(Path('.').glob('*.done')) if p.name.startswith(('bench_','ple_')) for r in summarize(p)]
    if results:
        with open('summary.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)
        print(Path('summary.csv').read_text())
