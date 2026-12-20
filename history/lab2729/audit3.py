from pathlib import Path
s=Path(__file__).with_name('audit_verified.py').read_text()
s=s.replace("verified_","v3_").replace("plan.json","plan3.json").replace("status.json","status3.json")
s=s.replace("            if j['lab']!='P29':",'''            if j.get('v3') and i==-3:
                counts=[sum(v for _,v in u) for u in r['trace'] if u]
                for w in r['workers']:
                    assert len(counts)==w['captures']==w['shadow']==len(w['audit'])>0
                    assert all(d['verified'] and 0<n==d['live']<=d['total'] for d,n in zip(w['audit'],counts))
            if j['lab']=='P29' and r['trace']==idx[i,'pr']['trace']:
                assert r['digest']==idx[i,'pr']['digest'],(i,arm,'same schedule')
            if j['lab']!='P29':''')
s=s.replace("pairs.append(dict(task=tag,mode=arm","pairs.append(dict(task=tag,topk=('stable' if j.get('stable') else 'native'),mode=arm")
s=s.replace("report=dict(asof=",'''report=dict(repaired=sum(j.get('v3',False) and j['tag'] in cache for j in plan),
                    p29_comparable=sum(r['matched_schedule'] for r in xs if r['task'].startswith('P29') and r['arm']!='pr'),
                    asof=''')
exec(compile(s,__file__,'exec'))
