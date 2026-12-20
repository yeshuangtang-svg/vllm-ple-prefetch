"""Local matched serving check. Runs one replica for one block. No external requests."""
import json
import os
import signal
import socket
import subprocess as sp
import sys
import time
import urllib.request
from pathlib import Path

label,tree,mode,block,group=sys.argv[1:]
os.environ["MODEL"]=str(Path("bench-view").resolve())
assert Path("private.json").is_file()
cfg=dict(disk_offload=True)
if mode=="bare":
    assert tree=="plain"
elif mode=="pr":
    cfg.update(disk_offload_reader="auto",disk_offload_threads=16,disk_offload_queue_depth=16,disk_offload_overlap=True)
elif mode!="main":
    assert mode in ("async","packed","buffered","basync","off")
    cfg.update(disk_direct_io=mode not in ("buffered","basync","off"),disk_prefetch=dict(buffered="packed",basync="async").get(mode,mode))
if mode!="bare":
    assert tree=="first" and mode in ("buffered","basync")
    cfg.pop("disk_direct_io")
assert not Path(label + ".jsonl").exists()
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = str(sock.getsockname()[1])
env = dict(os.environ, PLE_PORT=port, VLLM_USE_BREAKABLE_CUDAGRAPH="1",
           VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_ENABLE_V1_MULTIPROCESSING="1",
           HF_HUB_OFFLINE="1", NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
cmd = [
    sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", os.environ["MODEL"],
    "--host", "127.0.0.1", "--port", port, "--served-model-name", "plelab",
    "--tensor-parallel-size", "2", "--distributed-executor-backend", "mp",
    "--dtype", "bfloat16", "--kv-cache-dtype", "bfloat16",
    "--cudagraph-metrics","--disable-prefix-caching", "--no-async-scheduling",
    "--attention-config", '{"indexer_kv_dtype":"bf16"}',
    "--long-prefill-token-threshold", "0", "--max-num-batched-tokens", "8192",
    "--max-num-seqs", "16", "--max-model-len", "131104",
    "--enable-chunked-prefill", "--gpu-memory-utilization", "0.82", "--seed", "42",
    "--engram-config", json.dumps(cfg),
    "--compilation-config", json.dumps(dict(mode=0,cudagraph_mode="PIECEWISE",
       cudagraph_capture_sizes=[128,512,1024,2048,4096,8192],max_cudagraph_capture_size=8192)),
    "--additional-config", '{"gdn_prefill_backend":"triton"}',
]
log = Path(label + ".service")
Path(label+'.cmd.json').write_text(json.dumps(cmd))
print('launch',label,tree,mode,time.strftime('%T'),flush=True)
url = "http://127.0.0.1:" + port
with log.open("x") as out:
    p = sp.Popen(cmd, stdout=out, stderr=out, env=env)
try:
    for i in range(950):
        if p.poll() is not None:
            raise RuntimeError(f"server exited {p.returncode}, see {log}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=3) as h:
                if h.status == 200:
                    break
        except OSError:
            pass
        time.sleep(2)
    else:
        raise TimeoutError("server startup")
    import psutil
    ranks = []
    for child in psutil.Process(p.pid).children(recursive=True):
        try:
            names = {Path(f.path).name for f in child.open_files()
                     if f.path.endswith(".safetensors") and f.flags & os.O_DIRECT}
            if names:
                ranks.append(len(names))
        except psutil.NoSuchProcess:
            pass
    print(label, "O_DIRECT shards", ranks, flush=True)
    assert ranks == ([] if mode in ('main','off','buffered','basync','bare') else [11,11]), ranks
    Path(label+'.ready').touch()
    sp.run([sys.executable, "-u", "timings_buf.py",label,mode,block,group,str(p.pid)],
           env=env,check=True)
    with urllib.request.urlopen(url + "/metrics", timeout=15) as h:
        preemptions = sum(float(x.split()[-1]) for x in h.read().decode().splitlines()
                          if x.startswith("vllm:num_preemptions_total"))
    print("preemptions", preemptions)
    assert preemptions == 0
finally:
    if p.poll() is None:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=75)
        except sp.TimeoutExpired:
            p.kill()
            p.wait()
text = log.read_text(errors="replace")
assert "Breakable CUDA graph enabled" in text
assert not any(t in text for t in ("PLE direct read failed","PLE direct open unavailable","PLE lookahead failed"))
if mode=='pr':assert "O_DIRECT (io_uring," in text
print("VERIFIED",label)


