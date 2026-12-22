# Earlier asynchronous ablations and controlled correctness checks

This directory contains the earlier 10-pair experiments with swapped GPU assignments, including the experimental port to #66941. The [18-pair benchmark](../acceptance/README.md) used the complete unmodified #66941 on the same physical GPU pair.

[Overview](../README.md) · [PR text](../PR_BODY.md) · [Patch](../p28-main.patch) · [Historical comparisons](../history/README.md)

## Verify the records offline

Run both commands here. The first reconstructs requests, paired savings and summaries from eight services' JSONL files. It checks settings, concurrency, GPU swaps, sample counts and timing windows. The second verifies deterministic diagnostics and NLL summaries for 18 real documents. It also checks the #66941 port if the `cross` directory exists. Both use the Python standard library and require no GPU or checkpoint.

```bash
python -B score.py results --check
python -B check_quality.py results
```

The [synchronous scheduling data](../evidence/REPRO.md) came from an earlier revision. Keep its output directory separate.

## Identify the builds in the raw data

In the [summary](results/summary.csv), `ref` is the denominator for savings and `candidate` is the paired variant. All groups enabled asynchronous request scheduling in vLLM.

| Reference `ref` | Variant `candidate` | Change | Reader held fixed |
|---|---|---|---|
| `async` prefetch only | `packed` prefetch plus packing | Switch `disk_prefetch` within the same patch, with full and partial matching | This patch's Linux AIO direct reader |
| `pr` original #66941 | `port` #66941 plus full-hit packing | Apply [port.py](port.py) to a copy of #66941, reusing only exact chunk matches | #66941's io_uring direct reader |

These labels come from [serve.py](serve.py) and [mix.py](mix.py). Both references already prefetch. In the [historical table](../evidence/summary.csv), `packed` means the older patch, while `bare_warm` and `bare_cold` refer to the then-current main with warm and cold pages.

Correctness diagnostics also use `base` and `p28`. Check the directory to identify the comparison.

| Diagnostic | `base` | `p28` |
|---|---|---|
| [Main comparison](results/stable-summary.csv) | Upstream main `0de17f47` | This patch, `packed` |
| [Experimental port](results/cross/stable-summary.csv) | Original #66941 | #66941 with full-hit packing |
| [Ordered mixed batches](results/ordered/stable-summary.csv) | This patch, `async` | This patch, `packed` |

## Revisions and environment

| Input | Purpose |
|---|---|
| vLLM [0de17f47](https://github.com/vllm-project/vllm/commit/0de17f47d85b047f4180db3d5ef06b12ae884fb5) | Common base for main and the candidate |
| [p28-main.patch](../p28-main.patch) | Apply to main `0de17f47` and check the Git tree against [source-tree.txt](source-tree.txt) |
| [781b1a78](https://github.com/vllm-project/vllm/commit/781b1a7880c5ff62db0ff0cc49a4b27a161acb55) | Full source for #66941 |
| [port.py](port.py) | Add background packing and full-hit copies only to a separate #66941 tree for isolation. Do not stack it on the main patch. |

We used Linux x86-64, A800 80 GB, TP=2, Python 3.14.10, PyTorch 2.14.0+cu126, CUDA Toolkit 12.8, GCC 13 and orjson 3.12.0. Use local NVMe and an O_DIRECT-capable filesystem. Allow io_uring and Linux AIO in the kernel and container. The local Qwen4-35B-A3B BF16 checkpoint has 33 shards, 11 containing PLE. Settings were BF16 KV, PIECEWISE, compilation and prefix caching off, maximum context 131104, step budget 8192 and long-prompt threshold 0. Serving explicitly enabled asynchronous scheduling. Timings used native QSA.

These targeted tests, numerical checks and asynchronous serving runs used the corresponding Python source and a freshly built filesystem extension. The candidate reused the previous SM80 compute extensions after checking `csrc` sources other than the new reader. Both #66941 variants shared their original extensions. Full rebuilds are recorded separately. CPU compilation and numerical tests on GPUs 4 and 5 ran during timing. A host file lock serialized application request windows. Startup and background activity were uncontrolled. Retest absolute numbers on an idle machine.

## Build and launch

On the same machine, prepare a local vLLM Git clone with these commits and use absolute paths. Install each revision's build dependencies, including a local CUDA toolchain, following vLLM's build instructions. Record any dependency differences.

```bash
export KIT=$(pwd)
export ROOT=/absolute/path/to/empty-workspace
export VLLM=/absolute/path/to/vllm
export MODEL=/absolute/path/to/Qwen4-35B-A3B
export MAIN_SRC="$ROOT/main" FLASH_TREE="$ROOT/flash" PR_TREE="$ROOT/pr"
export BOTH_SRC="$FLASH_TREE" PLE_SOURCE="$MODEL"
export CUDA_DEVICE_ORDER=PCI_BUS_ID TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=20 NVCC_THREADS=2 VLLM_TARGET_DEVICE=cuda
base=0de17f47d85b047f4180db3d5ef06b12ae884fb5
git -C "$VLLM" worktree add --detach "$MAIN_SRC" "$base"
git -C "$VLLM" worktree add --detach "$FLASH_TREE" "$base"
git -C "$VLLM" worktree add --detach "$PR_TREE" 781b1a7880c5ff62db0ff0cc49a4b27a161acb55
git -C "$FLASH_TREE" apply --index "$KIT/../p28-main.patch"
test "$(git -C "$FLASH_TREE" write-tree)" = "$(cat "$KIT/source-tree.txt")"
for dir in "$MAIN_SRC" "$FLASH_TREE" "$PR_TREE"; do
  (cd "$dir" && python setup.py build_ext --inplace)
done
mkdir "$ROOT/run"
(cd "$ROOT/run" && bash "$KIT/reproduce.sh")
```

[serve.py](serve.py) contains the full launch command. [duo.sh](duo.sh) requires idle physical GPUs 0–3. The first assignment uses GPUs 0 and 1 for the reference and 2 and 3 for the candidate, then swaps them. Reserve the machine first. Both services use the same read-only checkpoint and shared lock, leaving original data and the system page cache intact. Each service checks 11 O_DIRECT files per TP rank and the preemption count. The services stop when the script exits.

## Measurement method

1. [mix.py](mix.py) runs two warmups and five measurements per workload per GPU assignment, yielding ten pairs. 32K and 128K mean 32768 and 131072 tokens. The mixed batches are [2048, 16384], [512, 2048, 4096, 16384] and [512, 1024, 2048, 4096] repeated twice for the eight-request case.
2. A thread barrier starts streaming requests together. Each slot uses fixed pseudorandom token IDs, eight greedy output tokens and no extra special tokens. TTFT spans HTTP submission through the first SSE event containing a token ID. Actual arrival order may vary.
3. Compute median request TTFT per batch and pair by assignment, workload and repetition. Savings per pair are `100 × (1 − candidate / reference)`. Each assignment compares different physical pairs, then swaps them to check placement effects. Report median paired savings. P95 uses nearest rank over all measured requests in each group. Single-request groups have few samples.
4. [summary.csv](results/summary.csv) contains both assignments, worst and best pairs, first-token and full-output match counts. [pairs.csv](results/pairs.csv) records TTFT per pair and [requests.csv](results/requests.csv) records each request. Repeated inputs cannot establish performance for independent users or a production SLA.
5. `async` is the reader policy. All four modes enabled asynchronous request scheduling. Abandoned, mismatched predictions can intentionally use buffered reads. These bypasses are excluded from the I/O error fallback counter.

## Correctness and stress tests

```bash
(cd "$FLASH_TREE" && python -m pytest --timeout=240 --tb=short -q tests/models/qwen4_exp/test_ple.py)
(cd "$FLASH_TREE" && python -m pytest --timeout=240 --tb=short -q tests/v1/kv_offload/tiering/test_fs_tier.py)
(cd "$KIT" && bash faults.sh "$FLASH_TREE")
(cd "$KIT" && PYTHONPATH="$FLASH_TREE" python stress.py)
mkdir "$ROOT/diagnose"
cp "$KIT"/../evidence/repro/{probes.py,native_probe.py,audit_probe.py,auditreport2.py,long11.py,quality11.py,settings.json,plan.json,forced_tokens.json} "$ROOT/diagnose/"
cd "$ROOT/diagnose"
export CUDA_VISIBLE_DEVICES=4,5
bash "$KIT/accuracy.sh"
# Supply real text separately as an array of objects with id and ids. Keep 18 documents and 76782 targets.
export PLE_CORPUS=/absolute/path/to/corpus.json
export VLLM_USE_BREAKABLE_CUDAGRAPH=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
for arm in base p28; do
  PYTHONPATH="$PWD/native_probe_$arm:$PWD" python -u quality11.py "real_$arm" "$arm"
done
python "$KIT/check_quality.py" .
```

The diagnostic fixes Top-K order and uses synchronous scheduling to check row bytes, logits and generated tokens. The quality script uses a separate 2048-token budget. These checks run separately from native QSA timing and cannot establish bitwise equivalence under native QSA. We retain text hashes and per-document statistics only. The archive excludes the corpus, weights and credentials.

[faults.cpp](faults.cpp) injects thread creation failures, io_setup failures, partial submissions, completion errors and short reads through a test interface without touching disk. [stress.py](stress.py) uses real O_DIRECT and four concurrent callers to check recovery after truncation, result bytes and resource counts. Interpret these tests separately. All probes run on copies.


### Verify the #66941 comparison

Keep the separate port tree after timing. Run the following checks in a different directory with their own probes. Native serving uses asynchronous scheduling. The diagnostic uses synchronous scheduling and controlled QSA ordering to reproduce matching inputs and schedules. Competing HTTP threads may produce different batches and outputs.

```bash
export PORT_TREE="$ROOT/run/port"
mkdir "$ROOT/cross"
(cd "$ROOT/cross" && bash "$KIT/port_check.sh")
```

In `cross`, `stable_base` denotes the original #66941 and `stable_p28` denotes #66941 with full-hit packing. Device counts of zero indicate that the probe did not collect device hashes.

### Verify mixed requests with asynchronous scheduling

We retested workloads with first-token differences under concurrent submission. We retained the `--async-scheduling` engine settings and fixed the input order for `async` and `packed` in the same build. Batches of two, four and eight requests covered 14 requests. Controlled QSA diagnostics establish data agreement only under identical schedules. Native HTTP runs can differ in arrival order, chunking, batch shapes and QSA behavior. We cannot attribute all differences to one operator.

```bash
mkdir "$ROOT/ordered"
(cd "$ROOT/ordered" && CUDA_VISIBLE_DEVICES=0,1 bash "$KIT/ordered.sh")
```

[Test launcher](ordered.sh) · [Diagnostic settings](ordered.py). In `ordered`, `stable_base` is this patch in `async` mode and `stable_p28` is `packed`.
