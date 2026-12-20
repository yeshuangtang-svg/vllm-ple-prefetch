"""Ten independently reloaded, counterbalanced rounds of the PLE comparison."""
import csv
import fcntl
import json
import os
from pathlib import Path
import socket
import statistics as st
import subprocess
import sys
import time

root=Path(__file__).resolve().parent
old_dir=root.parent/"qwen4_ple_s3_repeat_20261209"
sys.path.insert(0,str(old_dir))
import run as old

b=old.b
b.PORT=29871
b.URL=f"http://127.0.0.1:{b.PORT}"
old.ROOT=root
orders=[("ssd","cpu","gpu"),("cpu","gpu","ssd"),("gpu","ssd","cpu"),
        ("gpu","cpu","ssd"),("ssd","gpu","cpu"),("cpu","ssd","gpu")]


def session(i,arm):
    tag=f"r{i+1:02d}_{arm}"
    dest=root/(tag+".json")
    if dest.exists():
        return
    while any(old.nv.nvmlDeviceGetComputeRunningProcesses(h) for h in old.handles):
        print("WAIT",tag,flush=True)
        time.sleep(30)
    cmd=old.cpu_ref["cmd"].copy()
    cmd[cmd.index("--port")+1]=str(b.PORT)
    cmd.extend(["--ple",str(old.PLE)])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="6,7",CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if arm=="gpu":cmd[cmd.index("-ot")+1]="per_layer_token_embd[.]weight=CUDA1"
    if arm=="ssd":
        cmd[cmd.index("-lzm")+1]="on"
        env.update(LD_PRELOAD=str(old_dir/"cache_control.so"),PLE_BENCH_CONTROL=str(root/"control"),PLE_BENCH_FILE=str(old.PLE))
    with (root/(tag+".log")).open("wb") as log:
        p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    rows=[]
    try:
        print("LOAD",tag,p.pid,flush=True)
        old.ready(p.pid)
        alloc=b.snapshot(p.pid,old.handles,detail=True)
        assert alloc["gpu6"]>60*b.GIB and (alloc["gpu7"]>37*b.GIB if arm=="gpu" else alloc["gpu7"]<3*b.GIB)
        with old.PLE.open("rb",buffering=0) as f:
            if arm=="cpu":
                while f.read(32<<20): pass
            for n in (512,4096):
                warm=b.request(old.prompts[str(n)],128,p.pid,old.handles)
                assert warm["generation_sha"]==old.ref[n][1]
            for n in ((512,4096) if i%2==0 else (4096,512)):
                if arm=="ssd":
                    initial=old.cold_reset(f)
                    cold,working=old.run_request(p.pid,"cold",n,i,f,initial)
                    assert cold["before_pages"]==0 and cold["after_pages"]>100 and cold["io"]["read_bytes"]>0
                    before=old.s.residency(f)
                    hot,_=old.run_request(p.pid,"hot",n,i,f,before)
                    hot["coverage"]=int((working & before).sum())/int(working.sum())
                    assert hot["coverage"]>=.99 and hot["io"]["read_bytes"]==0
                    rows.extend([cold,hot])
                else:
                    before=old.s.residency(f) if arm=="cpu" else None
                    row,_=old.run_request(p.pid,arm,n,i,f,before)
                    if arm=="cpu":assert min(row["before_pages"],row["after_pages"])/row["total_pages"]>=.999
                    rows.append(row)
        b.save(dest,dict(round=i+1,arm=arm,pid=p.pid,cmd=cmd,loaded=alloc,rows=rows))
        print("DONE",tag,len(rows),flush=True)
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait()


def report():
    rows=[]
    for path in sorted(root.glob("r[0-9][0-9]_*.json")):
        session_data=json.loads(path.read_bytes())
        for r in session_data["rows"]:
            t=r["timings"]
            n=r["length"]
            assert t["prompt_n"]==n and t["predicted_n"]==128 and not t.get("cache_n",0)
            assert (r["prompt_sha"],r["generation_sha"])==old.ref[n]
            rows.append(dict(round=session_data["round"],condition=r["condition"],length=n,ttft=r["ttft_ms"]/1000,
                prefill=t["prompt_per_second"],decode=t["predicted_per_second"],rss=r["peak"]["VmRSS"]/b.GIB,
                gpu6=r["peak"]["gpu6"]/b.GIB,gpu7=r["peak"]["gpu7"]/b.GIB,read_MiB=r["io"]["read_bytes"]/2**20,
                output_sha=r["generation_sha"]))
    assert len(rows)==80
    with (root/"measurements.csv").open("w",newline="") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={}
    for n in (512,4096):
        summary[n]={}
        for cond in ("gpu","cpu","cold","hot"):
            group=[r for r in rows if (r["length"],r["condition"])==(n,cond)]
            assert sorted(r["round"] for r in group)==list(range(1,11))
            metrics={}
            for k in ("ttft","prefill","decode","rss","gpu6","gpu7","read_MiB"):
                vals=[r[k] for r in group]
                q=st.quantiles(vals,n=4,method="inclusive")
                metrics[k]=dict(median=st.median(vals),q1=q[0],q3=q[2],min=min(vals),max=max(vals))
            summary[n][cond]=metrics
    b.save(root/"summary.json",summary)


if __name__=="__main__":
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            probe.bind(("127.0.0.1",b.PORT))
        ctrl=root/"control"
        ctrl.mkdir(exist_ok=True)
        for name in ("request","reply"):
            if not (ctrl/name).exists():os.mkfifo(ctrl/name,0o600)
        for i in range(10):
            for arm in orders[i%len(orders)]:
                session(i,arm)
        report()
        print("COMPLETE",flush=True)
