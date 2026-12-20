"""Offline verification using the Python standard library, from the archive directory."""
import collections, hashlib, json, statistics, csv
from pathlib import Path as P

def lines(path):
    return [json.loads(x) for x in P(path).read_text(encoding="utf8").splitlines()]

for entry in P("SHA256SUMS").read_text().splitlines():
    sha, path = entry.split("  ",1)
    assert hashlib.sha256(P(path).read_bytes()).hexdigest() == sha, path
groups = collections.defaultdict(dict)
requests = 0
for f in P().glob("r[12]_*_*/timings.jsonl"):
    block, kind, arm = f.parent.name.split("_")
    for t in lines(f):
        if t["rep"] < 0:
            continue
        key = block, kind, t["tag"], t["input"], t["rep"]
        assert arm not in groups[key]
        groups[key][arm] = statistics.median(z["first"]-z["start"] for z in t["responses"])
        requests += len(t["responses"])
assert len(groups) == 110 and requests == 1560
for control in ("Bdirect","C"):
    for label in ("short","long","long00","long01","long02","split","reorder"):
        a = [100*(1-v["P"]/v[control]) for (_,k,t,_,_),v in groups.items() if label in (k,t)]
        print(control,label,round(statistics.median(a),3),sum(x>0 for x in a),len(a))
for mode in ("stable","native"):
    same = first = diff = exact = good = checked = 0
    for tag in ("long01","long02"):
        for i in range(3):
            stem = tag+"_"+str(i)
            x,y = [P(a+"_"+mode) for a in ("base","p28")]
            left,right = [json.loads((d/(stem+".json")).read_text())[0]["tokens"] for d in (x,y)]
            first += left[0]==right[0]
            exact += left==right
            for rank in (0,1):
                u,v = [lines(d/f"{stem}.{rank}.rows.jsonl") for d in (x,y)]
                assert len(u)==len(v)
                for a,b in zip(u,v):
                    if a[1] == b[1]:
                        same += 1
                        diff += a[2]!=b[2]
                l,r = [lines(d/f"{stem}.{rank}.logits.jsonl") for d in (x,y)]
                checked += 1
                good += l==r
    print(mode,dict(first=first,exact=exact,compared_rank_steps=same,weight_differences=diff,exact_logit_traces=good,rank_traces=checked))
    assert diff==0
    if mode=="stable":assert first==exact==6 and good==checked
ci=json.loads(P('ci_report.json').read_bytes())
for s in ('full','engram','aux','direct'):
    r=ci['ci_candidate_'+s]
    print(s,r['passed'],len(r['failed']),r['skipped'],'new failures',r['candidate_only'])
    assert not r['candidate_only']
print("Raw outcomes include a failed native equality gate. See quality.csv and final.json.")
