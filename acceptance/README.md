# Asynchronous serving on the same GPU pair

[Overview](../README.md) · [PR text](../PR_BODY.md) · [Summary](results/summary.csv) · [Batches](results/batches.csv) · [Paired latencies](results/pairs.csv) · [Resource use and tail latency](results/metrics.csv) · [Run log](results/run.txt) · [Build and script hashes](results/builds.txt) · [Final GPU state](results/released.csv)

## Question

How much does background packing reduce TTFT against main, the full #66941 and prefetch alone on the same server, A800 pair, scheduler and model? The first two comparisons measure the complete implementations. The third isolates packing.

| Log label | Revision | Behavior |
|---|---|---|
| `main` | Unmodified vLLM `0de17f47` | The inference thread performs buffered reads on demand. |
| `pr` | Full #66941 `781b1a78` without experimental changes | io_uring direct reads and prefetch. The inference thread restores row order. |
| `async` | `0de17f47` + [measured patch](../p28-main.patch) | Linux AIO direct reads and prefetch. The inference thread packs rows. |
| `packed` | Same patch, source tree `076f2ed5` | Linux AIO direct reads, prefetch and background packing. The consumer verifies row IDs before reuse. |

`async` names a reader policy. All four modes enable vLLM `--async-scheduling`. This run excludes the experimental port to #66941. We used Qwen4-35B-A3B BF16, local NVMe, TP=2, native QSA, BF16 KV, piecewise graphs, an 8192-token step budget, a maximum context of 131104 and no prefix caching. We sent explicit synthetic token IDs and streamed eight greedy tokens. See [serve.py](serve.py) and each server's `.ok` file for settings. All three source trees finished full builds before timing began.

## Timings and output checks

We measured 648 cold batches and 648 immediate replays in disjoint windows. We retained all formal measurements. Two warmup pairs (four batches) exceeded the write threshold and were excluded and rerun. No pages of the isolated shards were resident before any measured cold run. All 12 servers logged asynchronous scheduling and graph capture, with zero preemptions. The highest whole-device sample on GPUs 4 and 5 was 75,417 MiB, including a 9 GiB resident sample per GPU.

<details>
<summary>Cold reads, paired savings intervals and output agreement</summary>

Each row compares `packed` with the listed reference. MIX2/4/8 mean two, four and eight concurrent requests. First-token and full eight-token matches count individual requests.

| Prompt | Reference | Paired savings | 95% interval | Wins | First-token matches | All 8 tokens match |
|---|---:|---:|---:|---:|---:|---:|
| 2K | main | 28.45% | 26.5% ～ 28.8% | 18/18 | 18/18 | 16/18 |
| 2K | #66941 | 1.27% | 0.2% ～ 2.4% | 14/18 | 18/18 | 0/18 |
| 2K | async | -0.25% | -1.4% ～ 1.7% | 8/18 | 18/18 | 12/18 |
| 8K | main | 29.75% | 27.9% ～ 33.1% | 18/18 | 15/18 | 1/18 |
| 8K | #66941 | 2.26% | 1.3% ～ 3.3% | 18/18 | 16/18 | 0/18 |
| 8K | async | -0.03% | -0.6% ～ 0.8% | 9/18 | 17/18 | 2/18 |
| 16K | main | 45.55% | 44.3% ～ 46.4% | 18/18 | 9/18 | 1/18 |
| 16K | #66941 | 10.72% | 10.2% ～ 11.5% | 18/18 | 9/18 | 0/18 |
| 16K | async | 2.11% | 1.8% ～ 2.4% | 18/18 | 6/18 | 1/18 |
| 32K | main | 53.57% | 52.9% ～ 54.3% | 18/18 | 18/18 | 11/18 |
| 32K | #66941 | 16.30% | 15.8% ～ 17.0% | 18/18 | 18/18 | 2/18 |
| 32K | async | 4.53% | 4.0% ～ 4.7% | 18/18 | 18/18 | 10/18 |
| 64K | main | 57.05% | 56.5% ～ 57.4% | 18/18 | 18/18 | 18/18 |
| 64K | #66941 | 19.82% | 19.4% ～ 20.4% | 18/18 | 18/18 | 18/18 |
| 64K | async | 5.45% | 5.1% ～ 6.1% | 18/18 | 18/18 | 18/18 |
| 128K | main | 57.43% | 57.1% ～ 57.6% | 18/18 | 18/18 | 18/18 |
| 128K | #66941 | 21.39% | 20.6% ～ 22.0% | 18/18 | 18/18 | 16/18 |
| 128K | async | 5.86% | 5.7% ～ 6.5% | 18/18 | 18/18 | 18/18 |
| MIX2 | main | 41.28% | 39.0% ～ 43.9% | 18/18 | 36/36 | 28/36 |
| MIX2 | #66941 | 8.19% | -39.2% ～ 10.5% | 12/18 | 36/36 | 10/36 |
| MIX2 | async | 2.63% | 1.1% ～ 20.0% | 15/18 | 36/36 | 27/36 |
| MIX4 | main | 30.59% | 13.3% ～ 52.7% | 16/18 | 72/72 | 41/72 |
| MIX4 | #66941 | 7.61% | -25.4% ～ 20.4% | 11/18 | 72/72 | 38/72 |
| MIX4 | async | 4.72% | -20.0% ～ 18.1% | 10/18 | 72/72 | 41/72 |
| MIX8 | main | 19.37% | 4.7% ～ 41.6% | 15/18 | 127/144 | 66/144 |
| MIX8 | #66941 | 2.91% | -16.7% ～ 10.8% | 10/18 | 111/144 | 41/144 |
| MIX8 | async | -2.88% | -20.7% ～ 2.1% | 7/18 | 129/144 | 60/144 |

</details>

<details>
<summary>Immediate replay, paired savings intervals and output agreement</summary>

| Prompt | Reference | Paired savings | 95% interval | Wins | First-token matches | All 8 tokens match |
|---|---:|---:|---:|---:|---:|---:|
| 2K | main | 1.67% | -0.4% ～ 4.2% | 12/18 | 18/18 | 12/18 |
| 2K | #66941 | 2.19% | 0.1% ～ 4.2% | 13/18 | 18/18 | 0/18 |
| 2K | async | 0.11% | -2.2% ～ 2.3% | 9/18 | 18/18 | 14/18 |
| 8K | main | 0.64% | -0.1% ～ 1.8% | 13/18 | 17/18 | 3/18 |
| 8K | #66941 | 1.92% | 1.2% ～ 2.8% | 15/18 | 11/18 | 0/18 |
| 8K | async | -0.19% | -1.8% ～ 0.6% | 7/18 | 16/18 | 2/18 |
| 16K | main | 24.24% | 23.6% ～ 24.7% | 18/18 | 10/18 | 3/18 |
| 16K | #66941 | 10.48% | 9.6% ～ 11.3% | 18/18 | 10/18 | 0/18 |
| 16K | async | 2.26% | 1.7% ～ 3.2% | 18/18 | 5/18 | 2/18 |
| 32K | main | 35.88% | 35.3% ～ 36.8% | 18/18 | 18/18 | 14/18 |
| 32K | #66941 | 16.40% | 15.8% ～ 17.3% | 18/18 | 17/18 | 4/18 |
| 32K | async | 4.51% | 4.1% ～ 4.7% | 18/18 | 18/18 | 12/18 |
| 64K | main | 40.88% | 40.6% ～ 41.3% | 18/18 | 18/18 | 18/18 |
| 64K | #66941 | 19.66% | 18.6% ～ 20.3% | 18/18 | 18/18 | 18/18 |
| 64K | async | 5.56% | 5.4% ～ 5.8% | 18/18 | 18/18 | 18/18 |
| 128K | main | 43.39% | 42.9% ～ 43.6% | 18/18 | 18/18 | 17/18 |
| 128K | #66941 | 21.20% | 21.1% ～ 21.8% | 18/18 | 18/18 | 17/18 |
| 128K | async | 6.28% | 5.9% ～ 6.5% | 18/18 | 18/18 | 17/18 |
| MIX2 | main | 18.66% | -23.9% ～ 24.1% | 11/18 | 36/36 | 20/36 |
| MIX2 | #66941 | 10.26% | 8.7% ～ 41.3% | 15/18 | 36/36 | 8/36 |
| MIX2 | async | 1.62% | -25.4% ～ 3.7% | 12/18 | 36/36 | 23/36 |
| MIX4 | main | 18.66% | -20.6% ～ 50.4% | 11/18 | 72/72 | 36/72 |
| MIX4 | #66941 | 13.59% | -13.0% ～ 49.7% | 11/18 | 72/72 | 33/72 |
| MIX4 | async | 23.33% | -4.0% ～ 45.5% | 13/18 | 72/72 | 40/72 |
| MIX8 | main | 3.50% | -20.0% ～ 19.7% | 10/18 | 132/144 | 66/144 |
| MIX8 | #66941 | 9.05% | -15.9% ～ 17.5% | 12/18 | 109/144 | 43/144 |
| MIX8 | async | -2.21% | -8.8% ～ 8.4% | 7/18 | 128/144 | 55/144 |

</details>

## Pairing method

- Only the complete measurements on GPUs 4 and 5 are included. A preflight run of main on GPUs 2 and 3 failed while saving launch options at shutdown. The GPUs then became busy. We fixed logging and restarted from scratch on the new pair.
- We kept the physical pair fixed across three serial rotations, `main → pr → packed → async`, `pr → async → packed → main` and `packed → main → async → pr`. Each service ran two warmups and six measurements per workload in each rotation, giving 18 pairs. Reloading was necessary between versions. Match by rotation, input, repetition and cache phase. See `gap_s` for elapsed time between runs and `block1/2/3` for medians by rotation.
- Single prompts span 2K, 8K, 16K, 32K, 64K and 128K (1K = 1024 tokens). Mixed batches use [2048, 16384] at concurrency two, [512, 2048, 4096, 16384] at four, and [512, 1024, 2048, 4096] twice at eight. A client barrier releases concurrent requests together. Arrival order can vary.
- TTFT runs from HTTP submission to the first SSE event carrying a token ID. Take the median across requests in a batch and then across batches for the displayed milliseconds. Compute `100 × (1 − packed / reference)` per pair and report its median. Positive values indicate savings. The 95% intervals use 10,000 paired bootstrap resamples and reflect timing variation only. Three independent server rotations with repeated inputs cannot establish a production SLA.
- `metrics.csv` calculates P50/P95 over all requests. Throughput divides total input tokens by summed batch wall time, including eight streamed tokens and client overhead. CPU seconds and RSS cover the service process tree. Summed RSS can count shared pages multiple times. GPU memory is a whole-device reading after both phases, including resident samples. It does not measure model peak usage. Output agreement compares matching input slots and cannot isolate the cause of numerical differences.

## Cache and disk isolation

- We copied 11 PLE shards to a separate directory and verified each file. We applied `POSIX_FADV_DONTNEED` only to copies and used `mincore` to check residency, stopping above 128 resident pages. Cold pages refer to the Linux host page cache. SSD controller caches were uncontrolled.
- `cold` denotes the first read after eviction. `replay` repeats the same input immediately without another eviction. Main can reuse warm pages. O_DIRECT builds still read from storage, so replay differs from keeping PLE in RAM.
- A separate process held a 9 GiB read-only weight sample per GPU during service changes on GPUs 4 and 5. We checked sampled bytes before and after. The service never accessed these samples. We stopped the resident process and recorded the final device state.
- Services shared one disk lock, ran serially and waited for idle storage. We recorded device and process I/O for each request window. The 120 ms precheck allowed at most 1 MiB read, 2 MiB written, less than 10 ms busy and no outstanding requests at the end. If device reads minus process reads exceeded the greater of 8 MiB and 1% of device reads, or writes exceeded 32 MiB, we kept the record and reran both phases. The lock only coordinates cooperating jobs. It cannot guarantee exclusive use of a shared machine. See [work.py](work.py).
- Each `.jsonl` retains warmups, measurements and exclusions. Negative `rep` values denote warmups. We exclude `rejected=true` from statistics. Each `.ok` records GPUs, arguments, log checks, direct shard counts for both processes and preemptions.

## Offline verification

Run from this directory. No GPU or model is required.

```bash
python -B score.py --check
```

## Reproduce in a separate workspace

The test environment used Linux x86-64, SM80, Python 3.14.10, PyTorch 2.14.0+cu126, CUDA Toolkit 12.8 and GCC 13. Install psutil and the Python, CUDA and Rust build dependencies for each revision. Use a local SSD with direct I/O and enable io_uring. Prepare a local vLLM Git clone containing the commits above and a checkpoint directory. Run a writable copy of the scripts separately to preserve the archived data. Reserve at least 160 GiB of free disk for shard copies. The following commands assume physical GPUs 4 and 5 are idle.

```bash
set -euo pipefail
export REPO=/absolute/path/to/vllm-ple-prefetch
export VLLM=/absolute/path/to/vllm
export PLE_SOURCE=/absolute/path/to/Qwen4-35B-A3B
export ROOT=/absolute/path/to/new-empty-directory
mkdir -p "$ROOT"/{kit,run}
cp "$REPO"/acceptance/{run.sh,resident.py,work.py,shards.py,serve.py,score.py} "$ROOT/kit/"
export MAIN_TREE="$ROOT/main" PR_TREE="$ROOT/pr" FLASH_TREE="$ROOT/packed"
export CUDA_VISIBLE_DEVICES=4,5 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TORCH_CUDA_ARCH_LIST=8.0 VLLM_TARGET_DEVICE=cuda
base=0de17f47d85b047f4180db3d5ef06b12ae884fb5
git -C "$VLLM" worktree add --detach "$MAIN_TREE" "$base"
git -C "$VLLM" worktree add --detach "$PR_TREE" 781b1a7880c5ff62db0ff0cc49a4b27a161acb55
git -C "$VLLM" worktree add --detach "$FLASH_TREE" "$base"
git -C "$FLASH_TREE" apply --index "$REPO/p28-main.patch"
test "$(git -C "$FLASH_TREE" write-tree)" = 076f2ed5c2485f6270af60bc8ae108d11126719a
for dir in "$MAIN_TREE" "$PR_TREE" "$FLASH_TREE"; do
  (cd "$dir" && python setup.py build_ext --inplace)
done
cd "$ROOT/run"
python "$ROOT/kit/shards.py"
export SSD_LOCK="$ROOT/nvme.lock"
python -u "$ROOT/kit/resident.py" >resident.log 2>&1 &
export RESIDENT_PID=$!
release() { touch resident.release; wait "$RESIDENT_PID"; }
trap release EXIT
until test -f resident.ready; do kill -0 "$RESIDENT_PID"; sleep 2; done
bash "$ROOT/kit/run.sh"
release
trap - EXIT
sleep 6
nvidia-smi -i 4,5 --query-gpu=index,memory.used,utilization.gpu --format=csv >released.csv
python "$ROOT/kit/score.py" --dir .
python "$ROOT/kit/score.py" --dir . --check
```
