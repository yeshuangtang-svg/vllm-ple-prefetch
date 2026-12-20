"""Read-only measurement audit plus atomic CSV reports for successful cases."""
import os,sys,time,csv,statistics as st,json,math,collections,fcntl
from pathlib import Path
L=Path(__file__).resolve().parent
m=st.median
def pct(v,q):
    return round(sorted(v)[math.ceil(len(v)*q)-1],4) if v else ''
def save(name,rows):
    if not rows:return
    f=L/name
    t=f.with_suffix('.tmp')
    with t.open('w') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    t.replace(f)
def analyze(j):
    tag=j['tag']
    with (L/'runs'/tag/'raw.jsonl').open() as f:data=list(map(json.loads,f))
    idx={(r['rep'],r['mode']):r for r in data}
    arms=j['arms'];n=j['pairs'];reps=range(n)
    assert len(data)==len(idx)==(n+3)*len(arms)
    ref=idx[-3,'pr']
    for i in range(-3,n):
        for arm in arms:
            r=idx[i,arm]
            assert len(r['workers'])==2 and r['ms']>0 and all(0<t<=r['ms'] for t in r['ttfts'])
            if j.get('stable') and i==-3:assert all(w['qsa_calls']>0 for w in r['workers'])
            if j['lab']!='P29':
                assert r['same_output'] and r['same_schedule']
                if i==-3:assert all(a['hashes'] and a['hashes']==b['hashes'] for a,b in zip(r['workers'],ref['workers']))
            else:
                assert len(r['itl_ms'])==j['batch']*(j['new']-1)
                if i==-3:assert all(x['shadow']==len(x['hashes']) and x['shadow'] for x in r['workers'])
            assert not any(w['stats'].get('failed',0) for w in r['workers'])
    def ratio(x,y):return 100*(1-x/y)
    out=[];pairs=[]
    for arm in arms:
        rows=[idx[i,arm] for i in reps]
        refs=[idx[i,'pr'] for i in reps]
        first=[x for r in rows for x in r['ttfts']]
        gaps=[x for r in rows for x in r.get('itl_ms',[])]
        tpot=[x for r in rows for x in r.get('tpot_ms',[])]
        scores=[ratio(a['ms'],b['ms']) for a,b in zip(rows,refs)]
        tt=[ratio(a['ttft'],b['ttft']) for a,b in zip(rows,refs)]
        counts=collections.Counter(r['choice'] for r in rows)
        stage=collections.Counter()
        for r in rows:stage.update(r['workers'][0]['stats'])
        out.append(dict(task=tag,topk=('stable' if j.get('stable') else 'native'),arm=arm,selections=json.dumps(counts),budget=j['budget'],chunk=j['chunk'],batch=j['batch'],
             length=j['length'],new=j['new'],arrival=j.get('arrival',j['gap']),pairs=n,ms=round(m(r['ms'] for r in rows),3),
             saved=round(m(scores),3),wins=sum(s>0 for s in scores),ttft_saved=round(m(tt),3),ttft_p50=round(m(first),3),ttft_p95=pct(first,.95),
             ttft_p99=pct(first,.99),tpot_p50=pct(tpot,.5),itl_p95=pct(gaps,.95),itl_p99=pct(gaps,.99),
             tok_s=round(m(j['batch']*j['new']*1000/r['ms'] for r in rows),3),
             issued=stage['issued'],exact=stage['exact'],partial=stage['partial'],wait_ms=round(stage['wait_ms']/n,4),matched_schedule=sum(a['trace']==b['trace'] for a,b in zip(rows,refs)),
             matched_output=sum(a['digest']==b['digest'] for a,b in zip(rows,refs)),mismatch_at_same_schedule=sum(a['trace']==b['trace'] and a['digest']!=b['digest'] for a,b in zip(rows,refs))))
        for r,b,score,ttft in zip(rows,refs,scores,tt):
            pairs.append(dict(task=tag,mode=arm,choice=r['choice'],rep=r['rep'],ms=r['ms'],reference_ms=b['ms'],saved=score,ttft=r['ttft'],ref_ttft=b['ttft'],ttft_saved=ttft,
                            same_schedule=r['trace']==b['trace'],same_token=r['digest']==b['digest']))
    return out,pairs
def main():
    lock=(L/'verified_audit.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cache={};plan=json.loads((L/'plan.json').read_text())
    while True:
        bad=[];xs=[];ys=[];counts=collections.Counter()
        for j in plan:
            tag=j['tag'];root=L/'runs'/tag
            if (root/'error').exists():
                retry=L/'runs'/(tag+'_stable')
                if (retry/'ok').exists():
                    tag=tag+'_stable';root=retry;j=dict(j,tag=tag,stable=True)
                else:
                    bad.append([tag,'engine error'])
            if not (root/'ok').exists():continue
            if tag not in cache:
                try:cache[tag]=analyze(j)
                except Exception as exc:bad.append([tag,repr(exc)]);continue
            a,b=cache[tag];xs+=a;ys+=b;counts[j['lab']]+=1
        save('verified_summary.csv',xs);save('verified_timings.csv',ys)
        report=dict(asof=time.strftime('%F %T'),done=counts,formal=len(ys),issues=bad,
                    mismatches=sum(r['mismatch_at_same_schedule'] for r in xs),total=len(plan))
        t=L/'verified_audit.tmp';t.write_text(json.dumps(report));t.replace(L/'verified_audit.json')
        if '--once' in sys.argv or json.loads((L/'status.json').read_text())['status']!='executing':print(report);break
        time.sleep(15)
if __name__=='__main__':main()
