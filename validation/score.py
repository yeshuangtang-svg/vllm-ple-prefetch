"""Offline replay. One pair is a batch at a fixed block, workload and replicate."""
import csv, json, math, statistics, sys
from pathlib import Path

med = statistics.median
lengths = {"32k":[32768],"128k":[131072],"mix2":[2048,16384],
           "mix4":[512,2048,4096,16384],"mix8":[512,1024,2048,4096]*2}

def q95(xs):
    return sorted(xs)[math.ceil(0.95*len(xs))-1]

def emit(path, rows, check):
    import io
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=rows[0].keys(),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data=buf.getvalue().encode()
    if check:
        if path.read_bytes()!=data:
            raise ValueError(f"Result mismatch: {path}")
    else:
        path.write_bytes(data)

def main(d,check=False):
    batches={}
    windows=[]
    requests=[]
    pairs=[]
    summary=[]
    for names in (("pr","port"),("async","packed")):
        for block in (1,2):
            for pos, arm in enumerate(names):
                name=f"{arm}-{block}"
                meta=json.loads((d/(name+".ok")).read_bytes())
                assert meta["preemptions"]==0 and meta["direct_shards"]==[11,11]
                audit=d/(name+".checks.json")
                if audit.exists():
                    h=json.loads(audit.read_bytes())
                    assert h["async_requested"] and h["breakable_graph"]
                    assert h["io_uring"] == (arm in ("pr","port"))
                    assert not any(h[k] for k in ("direct_open_errors","direct_read_errors","prefetch_errors"))
                argv=meta["args"]
                assert "--async-scheduling" in argv and "--disable-prefix-caching" in argv
                assert argv[argv.index("--max-num-batched-tokens")+1]=="8192"
                assert argv[argv.index("--tensor-parallel-size")+1]=="2"
                cfg=json.loads(argv[argv.index("--engram-config")+1])
                assert cfg["disk_offload"]
                if arm in ("pr","port"):
                    assert cfg["disk_offload_overlap"] and cfg["disk_offload_reader"]=="auto"
                else:
                    assert cfg["disk_direct_io"] and cfg["disk_prefetch"]==arm
                for line in (d/(name+".jsonl")).read_bytes().splitlines():
                    r=json.loads(line)
                    assert (r["block"],r["arm"])==(block,arm)
                    assert r["pair"]==("0,1" if pos==block-1 else "2,3")
                    n=r["case"]
                    assert r["lengths"]==lengths[n]
                    key=arm,block,n,r["rep"]
                    assert key not in batches and r["rep"] in range(-2,5)
                    assert r["end"]>r["start"] and len(r["tokens"])==len(r["ttft"])==len(lengths[n])
                    assert all(len(t)==8 for t in r["tokens"])
                    assert all(math.isfinite(t) and t>0 for t in r["ttft"])
                    windows.append((r["start"],r["end"]))
                    batches[key]=r
                    if r["rep"]>=0:
                        for j,t in enumerate(r["ttft"]):
                            requests.append(dict(arm=arm,block=block,pair=r["pair"],case=n,rep=r["rep"],slot=j,
                                                 length=lengths[n][j],ttft_ms=t,first=r["tokens"][j][0]))
        for n in lengths:
            raw=[[],[]]
            rows=[]
            for block in (1,2):
                for rep in range(5):
                    a,b=[batches[k,block,n,rep] for k in names]
                    ta,tb=med(a["ttft"]),med(b["ttft"])
                    raw[0]+=a["ttft"]
                    raw[1]+=b["ttft"]
                    matches=list(zip(a["tokens"],b["tokens"]))
                    rows.append(dict(ref=names[0],candidate=names[1],case=n,block=block,rep=rep,
                                     first_arm=a["arm"] if a["start"]<b["start"] else b["arm"],
                                     ref_ms=ta,new_ms=tb,saved_pct=100*(1-tb/ta),
                                     first=sum(x[0]==y[0] for x,y in matches),
                                     exact=sum(x==y for x,y in matches),count=len(matches)))
            pairs.extend(rows)
            pct=[v["saved_pct"] for v in rows]
            summary.append(dict(ref=names[0],candidate=names[1],case=n,
                                ref_ms=med([v["ref_ms"] for v in rows]),new_ms=med([v["new_ms"] for v in rows]),
                                pct=med(pct),min_pct=min(pct),max_pct=max(pct),wins=sum(v>0 for v in pct),pairs=len(rows),
                                block1=med(pct[:5]),block2=med(pct[5:]),ref_p95=q95(raw[0]),new_p95=q95(raw[1]),
                                first=sum(v["first"] for v in rows),exact=sum(v["exact"] for v in rows),count=len(raw[0])))
    windows.sort()
    assert len(batches)==280 and len(pairs)==100 and len(requests)==640
    assert all(a[1]<=b[0] for a,b in zip(windows,windows[1:]))
    for name,x in zip(("requests","pairs","summary"),(requests,pairs,summary)):
        emit(d/(name+".csv"),x,check)
    for v in summary:
        print("{ref} -> {candidate} {case} {ref_ms:.1f} -> {new_ms:.1f} ms {pct:+.2f}% {wins}/{pairs}, blocks {block1:+.2f} {block2:+.2f}, P95 {ref_p95:.1f} -> {new_p95:.1f}, first {first}/{count}".format(**v))

if __name__=="__main__":
    main(Path(sys.argv[1] if len(sys.argv)>1 else "results"),"--check" in sys.argv)
