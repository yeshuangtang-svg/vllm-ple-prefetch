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

arm, block = sys.argv[1:]
label = arm + "-" + block
assert arm in ("main","pr","async","packed")
cfg = dict(disk_offload=True)
if arm == "pr":
    cfg.update(disk_offload_reader="auto",disk_offload_threads=16,disk_offload_queue_depth=16,disk_offload_overlap=True)
elif arm != "main":
    cfg.update(disk_direct_io=True,disk_prefetch=arm)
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
    "--disable-prefix-caching", "--async-scheduling",
    "--attention-config", '{"indexer_kv_dtype":"bf16"}',
    "--long-prefill-token-threshold", "0", "--max-num-batched-tokens", "8192",
    "--max-num-seqs", "16", "--max-model-len", "131104",
    "--enable-chunked-prefill", "--gpu-memory-utilization", "0.82", "--seed", "42",
    "--engram-config", json.dumps(cfg),
    "--compilation-config", json.dumps(dict(mode=0,cudagraph_mode="PIECEWISE",
       cudagraph_capture_sizes=[128,512,1024,2048,4096,8192],max_cudagraph_capture_size=8192)),
    "--additional-config", '{"gdn_prefill_backend":"triton"}',
]
assert cmd[4] == os.environ["MODEL"]
args = ["$MODEL", *cmd[5:]]
Path(label+".args").write_text(json.dumps(args))
log = Path(label + ".log")
url = "http://127.0.0.1:" + port
with log.open("x") as out:
    p = sp.Popen(cmd, stdout=out, stderr=out, env=env, start_new_session=True)
def on_term(*_):
    raise SystemExit(143)
signal.signal(signal.SIGTERM, on_term)
try:
    for i in range(600):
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
    assert ranks == ([] if arm == "main" else [11,11]), ranks
    text = log.read_text(errors="replace")
    assert "'async_scheduling': True" in text and "Breakable CUDA graph enabled" in text
    assert arm != "pr" or "O_DIRECT (io_uring," in text
    Path(label+'.ready').touch()
    sp.run([sys.executable,"-u",str(Path(__file__).with_name("work.py")),arm,block,str(p.pid)],env=env,check=True,timeout=3000)
    with urllib.request.urlopen(url + "/metrics", timeout=15) as h:
        values = [float(x.split()[-1]) for x in h.read().decode().splitlines()
                  if x.startswith("vllm:num_preemptions_total")]
        assert values
        preemptions = sum(values)
    print("preemptions", preemptions)
    assert preemptions == 0
finally:
    if p.poll() is None:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=75)
        except sp.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
text = log.read_text(errors="replace")
assert "Breakable CUDA graph enabled" in text
assert not any(t in text for t in ("PLE direct read failed","PLE direct open unavailable","PLE lookahead failed"))
if arm == "pr":
    assert "O_DIRECT (io_uring," in text and "PLE overlap read failed" not in text
assert "Graph capturing finished" in text
Path(label+'.ok').write_text(json.dumps(dict(
    arm=arm, block=int(block), visibility=os.environ["CUDA_VISIBLE_DEVICES"],
    preemptions=preemptions, direct_shards=ranks, args=args,
    async_log="'async_scheduling': True" in text, io_uring="O_DIRECT (io_uring," in text,
    graph="Graph capturing finished" in text,
    read_error=any(x in text for x in ("PLE direct read failed","PLE direct open unavailable","PLE lookahead failed","PLE overlap read failed")))))
print("VERIFIED", label)
