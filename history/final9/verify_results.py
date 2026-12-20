"""From the archive root run python -B verify_results.py (standard library)."""
from pathlib import Path
import csv, hashlib, json, statistics
from collections import defaultdict

def lines(p):
    return [json.loads(line) for line in Path(p).read_bytes().splitlines()]

def read(p):
    return json.loads(Path(p).read_bytes())

for line in Path("SHA256SUMS").read_text().splitlines():
    h, name = line.split("  ", 1)
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == h, name

groups = defaultdict(dict)
n = batches = 0
for f in Path().glob("r[12]_*_*/timings.jsonl"):
    block, kind, arm = f.parent.name.split("_")
    for r in lines(f):
        if r["rep"] < 0:
            continue
        key = block, kind, r["tag"], r["input"], r["rep"]
        a = arm, r["cache"]
        assert a not in groups[key] and arm == r["arm"]
        groups[key][a] = statistics.median(t["first"] - t["start"] for t in r["responses"])
        n += len(r["responses"])
        batches += 1

assert len(groups) == 110 and batches == 770 and n == 3640
assert all(len(v) == 7 for v in groups.values())
print("Batches, requests:", batches, n)
with open("savings.csv", newline="", encoding="utf8") as h:
    for r in csv.DictReader(h):
        if r["scope"] not in ("all", "long00", "long01", "long02", "reorder", "split") or r["subset"] != "all" or r["arm"] != "P":
            continue
        a = r["control"], r["cache"]
        v = [100*(1-d["P","direct"]/d[a]) for (_,kind,tag,_,_),d in groups.items()
             if kind == r["kind"] and r["scope"] in ("all", tag)]
        delta = statistics.median(v)
        assert abs(delta-float(r["ttft"])) < 1e-5 and len(v)==int(r["n"])
        assert sum(x>0 for x in v)==int(r["wins"])
        print(r["kind"],r["scope"],a,round(delta,3),r["wins"],"/",len(v))

for mode in ("stable","native"):
    ids = same = first = exact = requests = 0
    for tag in ("long01","long02","long00","long04"):
        for i in range(3 if tag in ("long01","long02") else 1):
            keys = [str(Path(k+"_"+mode)/(tag+"_"+str(i))) for k in ("base","p28")]
            u,v = [read(x+".json") for x in keys]
            assert len(u)==len(v)
            for a,b in zip(u,v):
                first += a["tokens"][0]==b["tokens"][0]
                exact += a["tokens"]==b["tokens"]
                requests += 1
            for rank in (0,1):
                l,r = [lines(x+f".{rank}.rows.jsonl") for x in keys]
                assert len(l)==len(r)
                ids += sum(a[:2]==b[:2] for a,b in zip(l,r))
                same += sum(a==b for a,b in zip(l,r))
    print(mode, first, exact, requests, ids, same)
    assert same==ids and requests==first==11
    assert exact==(11 if mode=="stable" else 7)

assert all(t["exact"] for t in read("quality.json") if t["ref"].endswith("stable"))
forced = read("forced.json")
assert all(t["same_history"] and t["rows"]["equal"] for t in forced)
assert sum(t["rows"]["n"][0] for t in forced)==68
assert not all(t["logits"]["equal"] for t in forced)
ci=read("ci_report.json")
for s in ("full","engram","aux"):
    x=ci["ci_candidate_"+s]
    assert not x["candidate_only"] and not x["missing"] and not x["new_skips"]
    print(s,x["passed"],len(x["failed"]),x["skipped"])
assert len(read("audit.json")["servers"])==20
print("Archive verified. Native logit equality failed. See quality.csv and forced.json.")
