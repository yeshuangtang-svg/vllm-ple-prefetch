"""Retain a read-only checkpoint sample on each card across service restarts.
Checks bytes on acquisition and release. The servers still read the independent SSD copy.
"""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import torch

assert os.environ["CUDA_VISIBLE_DEVICES"]=="4,5" and torch.cuda.device_count()==2
parent=os.getppid()
src=Path(os.environ["PLE_SOURCE"])
index=json.loads((src/"model.safetensors.index.json").read_bytes())["weight_map"]
files=sorted({v for k,v in index.items() if "ngram_embedding.shard_" in k})
assert len(files)==11
size=9*2**30
buffers=[]
for i in range(2):
    assert torch.cuda.mem_get_info(i)[0] > 77*2**30
    buffers.append(torch.empty(size,dtype=torch.uint8,device=f"cuda:{i}"))
for i,buf in enumerate(buffers):
    pos=0
    for name in files[3*i:3*i+3]:
        with (src/name).open("rb") as f:
            while pos<size:
                chunk=bytearray(f.read(min(size-pos,32*2**20)))
                if not chunk: break
                buf[pos:pos+len(chunk)].copy_(torch.frombuffer(chunk,dtype=torch.uint8))
                pos+=len(chunk)
    assert pos==size
def sample():
    return [hashlib.sha256(bytes(b[::2**20].cpu().tolist())).hexdigest() for b in buffers]
before=sample()
print("resident bytes per GPU",size,before,flush=True)
Path("resident.ready").touch()
while os.getppid()==parent and not Path("resident.release").exists():
    time.sleep(1)
assert before==sample()
print("sample check passed",flush=True)
