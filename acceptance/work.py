"""One synchronous measurement client for a local asynchronous vLLM service."""
import concurrent.futures as cf
import ctypes
import hashlib
import json
import mmap
import os
import random
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
import psutil
from shards import cold, files, target

CASES = {f"{n}k": [1024*n] for n in (2, 8, 16, 32, 64, 128)}
CASES.update(mix2=[2048,16384], mix4=[512,2048,4096,16384],
             mix8=[512,1024,2048,4096]*2)
M = 1 << 20


def make_tokens(length, i):
    rng = random.Random(34322 + (length == 131072) + 17*i)
    return [rng.randrange(200,20000) for _ in range(length)]


def request(seq, barrier):
    data = dict(model="plelab", prompt=seq, temperature=0, max_tokens=8,
                ignore_eos=True, add_special_tokens=False, stream=True,
                return_token_ids=True, stream_options={"include_usage":True})
    req = urllib.request.Request("http://127.0.0.1:" + os.environ["PLE_PORT"]
        + "/v1/completions", json.dumps(data).encode(), {"Content-Type":"application/json"})
    ids = []
    first = usage = None
    done = False
    barrier.wait(timeout=60)
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            stamp = time.perf_counter()
            r = json.loads(payload)
            if r.get("usage"):
                usage = r["usage"]
            for c in r.get("choices", []):
                ts = c.get("token_ids") or []
                if ts and first is None:
                    first = stamp
                ids.extend(ts)
    assert done and len(ids) == 8 and usage["prompt_tokens"] == len(seq)
    return (first-start)*1000, ids, (time.perf_counter()-start)*1000


def resident():
    pages = 0
    lib = ctypes.CDLL(None, use_errno=True)
    for x in files:
        with (target/x).open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY) as v:
            n = (len(v)+4095)//4096
            a = (ctypes.c_ubyte*n)()
            assert lib.mincore(ctypes.c_void_p(ctypes.addressof(ctypes.c_ubyte.from_buffer(v))),
                               ctypes.c_size_t(len(v)), a) == 0
            pages += bytes(a).count(1)
    return pages


def run():
    arm, b, pid = sys.argv[1:]
    block = int(b)
    label = f"{arm}-{block}"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4,5"
    assert len(files) == 11 and target.resolve() == Path(os.environ["MODEL"]).resolve()
    dev = target.stat().st_dev
    stat = Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}/stat")
    assert stat.exists()
    proc = psutil.Process(int(pid))
    procs = [proc]+proc.children(recursive=True)
    def snap():
        t = rss = rd = 0
        for p in procs:
            try:
                c = p.cpu_times()
                t += c.system+c.user
                rss += p.memory_info().rss
                rd += p.io_counters().read_bytes
            except psutil.NoSuchProcess:
                continue
        return t, rss, rd

    def disk():
        s = list(map(int,stat.read_text().split()))
        return s[2]*512, s[6]*512, s[8], s[9]

    def quiet():
        for i in range(900):
            a = disk()
            time.sleep(0.12)
            z = disk()
            if z[0]-a[0] <= M and z[1]-a[1] <= 2*M and not z[2] and z[3]-a[3] < 10:
                return i
            time.sleep(0.5)
        raise RuntimeError("NVMe remained busy")

    inputs = {k:[make_tokens(n,i) for i,n in enumerate(ns)] for k,ns in CASES.items()}
    digests = {k:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest()
               for k,v in inputs.items()}

    def execute(pool, seq):
        barrier = threading.Barrier(len(seq))
        a = snap()
        d = disk()
        start = time.time()
        data = list(pool.map(lambda tokens:request(tokens,barrier),seq))
        end = time.time()
        e = disk()
        z = snap()
        return dict(start=start,end=end,ttft=[x[0] for x in data],tokens=[x[1] for x in data],
                    e2e_ms=[x[2] for x in data],cpu_s=round(z[0]-a[0],5),rss=z[1],
                    proc_read=z[2]-a[2],read=e[0]-d[0],write=e[1]-d[1],busy_ms=e[3]-d[3])

    def measure(key, rep, out):
        seq = inputs[key]
        with cf.ThreadPoolExecutor(len(seq)) as pool:
            for attempt in range(6):
                for k in range(6):
                    pages, total = cold()
                    if pages == 0:
                        break
                    time.sleep(0.3)
                if pages > 128:
                    raise RuntimeError(f"residual pages {pages} of {total}")
                waits = quiet()
                first = execute(pool,seq)
                after = resident()
                second = execute(pool,seq)
                mem = subprocess.check_output(["nvidia-smi","-i","4,5",
                    "--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True)
                gpu = [int(x) for x in mem.split()]
                rows = []
                for phase,m in [("cold",first), ("replay",second)]:
                    # Disk-wide traffic not accounted for by serving processes.
                    extra = m["read"]-m["proc_read"]
                    noise = (extra > max(8*M,0.01*m["read"]) or m["write"] > 32*M)
                    rows.append(dict(arm=arm,block=block,case=key,rep=rep,phase=phase,
                        lengths=CASES[key],input_sha=digests[key],attempt=attempt,
                        unaccounted_read=extra,noise=noise,idle_retries=waits,
                        resident_before=pages if phase=="cold" else after,total_pages=total,
                        gpu_mib=gpu,**m))
                reject = any(x["noise"] for x in rows)
                for row in rows:
                    row["rejected"] = reject
                    print(json.dumps(row),file=out,flush=True)
                if not reject:
                    break
                print("SSD retry",label,key,rep,attempt,[(x["unaccounted_read"],x["write"]) for x in rows],flush=True)
                time.sleep(2)
            else:
                raise RuntimeError("recurrent disk interference")
    with open(label+".jsonl","x") as out:
        for rep in range(-2,6):
            keys = list(CASES)
            random.Random(7100 + 100*block + rep).shuffle(keys)
            for key in keys:
                measure(key,rep,out)
            print(time.strftime("%T"),label,"repetition",rep,"done",flush=True)


if __name__ == "__main__":
    run()
