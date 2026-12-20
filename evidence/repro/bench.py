"""Single-request reproduction for local vLLM. No network calls in --check mode."""
import os
import argparse
import hashlib
import json
import random
import statistics
import time
import urllib.request
from pathlib import Path

CASES = [(8192,34321),(32768,34322),(131072,34323)]
def tokens(length,seed):
    rng=random.Random(seed)
    return [rng.randrange(200,20000) for _ in range(length)]

def run(seq):
    data=dict(model="plelab",prompt=seq,temperature=0,max_tokens=8,ignore_eos=True,
              add_special_tokens=False,stream=True,return_token_ids=True,
              stream_options={"include_usage":True})
    req=urllib.request.Request("http://127.0.0.1:" + os.environ.get("PLE_PORT","8000") + "/v1/completions",
                               json.dumps(data).encode(),{"Content-Type":"application/json"})
    ids=[]
    first=usage=None
    start=time.perf_counter()
    done=False
    with urllib.request.urlopen(req,timeout=300) as resp:
        for raw in resp:
            if not raw.startswith(b"data:"): continue
            s=raw[5:].strip()
            if s==b"[DONE]":
                done=True
                break
            stamp=time.perf_counter()
            r=json.loads(s)
            if r.get("usage"): usage=r["usage"]
            for c in r.get("choices",[]):
                ts=c.get("token_ids") or []
                if ts and first is None: first=stamp
                ids.extend(ts)
    assert done and len(ids)==8 and usage["prompt_tokens"]==len(seq)
    return (first-start)*1000,ids

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['async','packed'])
    ap.add_argument('--block',choices=[1,2],type=int)
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--score',action='store_true')
    a=ap.parse_args()
    specs=json.loads(Path("inputs.json").read_text())
    if a.score:
        for n,_ in CASES:
            pairs=[]
            for b in (1,2):
                arms=[]
                for mode in ("async","packed"):
                    rows=[json.loads(x) for x in Path(f"{mode}-{b}.jsonl").read_text().splitlines()]
                    arms.append({r["rep"]:r for r in rows if r["n"]==n and r["rep"]>=0})
                for i in range(5):
                    x,y=[arm[i] for arm in arms]
                    assert x["sha"]==y["sha"]==specs[str(n)]
                    pairs.append((1-y["ms"]/x["ms"])*100)
            print(n,round(statistics.median(pairs),3),sum(p>0 for p in pairs),len(pairs))
        return
    cases={}
    for n,seed in CASES:
        seq=tokens(n,seed)
        sha=hashlib.sha256(json.dumps([seq],separators=(",",":")).encode()).hexdigest()
        assert sha==specs[str(n)]
        cases[n]=(seq,sha)
    if a.check:
        print("Prompt hashes verified",list(cases))
        return
    if not a.mode or not a.block: ap.error("--mode and --block are required")
    with Path(f"{a.mode}-{a.block}.jsonl").open('x') as f:
        for rep in range(-2,5):
            order=list(cases)
            random.Random(315+rep+(40 if a.block==2 else 0)).shuffle(order)
            for n in order:
                seq,sha=cases[n]
                ms,ids=run(seq)
                print(json.dumps(dict(n=n,sha=sha,rep=rep,ms=ms,ids=ids)),file=f,flush=True)
if __name__=='__main__':main()

