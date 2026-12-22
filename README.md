# Prefetching and packing disk-backed PLE rows in vLLM

[**vLLM PR #75914**](https://github.com/vllm-project/vllm/pull/75914) · [Code changes](https://github.com/vllm-project/vllm/pull/75914/files) · [All results](EXPERIMENTS.md) · [Reproduction guide](acceptance/README.md) · [Earlier experiments](history/README.md) · [CUDA Graph follow-up](live-rows/README.md)

Qwen4-35B-A3B has a **38.15 GiB** BF16 PLE embedding table. Storing it on SSD saves GPU memory, but the CPU must read the rows for each prompt chunk and put them in the order the model expects. **While the GPU processes one chunk, a CPU worker reads and packs the rows for the next.**

For a single 128K prompt with cold file pages, median time to first token (TTFT) fell from **13.39 s** on upstream main and **7.24 s** on the original #66941 to **5.70 s** with this patch. Moving packing to the background alone saved **5.86%** with the reader and prefetch policy held fixed. We measured this on two A800 GPUs with BF16, TP=2 and local NVMe. Short prompts and mixed batches behaved differently.

## Why pack rows after reading them?

Suppose the model requests rows `[7, 3, 7, 9]` in token and head order. The reader only needs three distinct rows. The CPU must restore the order and include row 7 twice before copying the weights to the GPU.

```text
Requested row IDs        7    3    7    9
Unique rows from SSD    W3   W7   W9
Rows sent to the GPU    W7   W3   W7   W9
```

![Upstream main reads and packs on the inference thread. PR #66941 moves reads to a worker. The packed mode moves both operations to the worker.](figures/workflow.svg)

[Upstream main](https://github.com/vllm-project/vllm/blob/0de17f47d85b047f4180db3d5ef06b12ae884fb5/vllm/models/qwen4_exp/nvidia/ngram_embedding.py) uses buffered reads on demand. [#66464](https://github.com/vllm-project/vllm/pull/66464) proposed batched direct reads. [#66941](https://github.com/vllm-project/vllm/pull/66941) prefetches with io_uring and leaves packing to the inference thread. The green boxes show where packing happens. This patch uses Linux AIO for direct reads and lets the worker pack rows in `packed` mode. Linux AIO and io_uring are two asynchronous I/O interfaces on Linux.

### What if the scheduler changes the next batch?

1. **Predict only known input.** The CPU uses scheduler progress to locate the next prompt chunk. The GPU computes row IDs with the model's existing hash. Pure decode steps and steps with draft tokens skip prediction.
2. **Verify actual row IDs before reuse.** A full match takes one contiguous copy per weight plane. On a partial match, copy the verified prefix or suffix, match the remaining rows by ID and read missing rows.
3. **Avoid waiting for stale work.** If an unrelated prediction is still in flight, the inference thread uses buffered reads. Direct I/O failures trigger a retry per plane. A truncated weight row still raises an error.

[Prefetch and matching](https://github.com/yeshuangtang-svg/vllm/blob/d2bdd1e08c138ca69938d6040d21c26886e85ea8/vllm/models/qwen4_exp/nvidia/ple_prefetch.py) · [Model integration](https://github.com/yeshuangtang-svg/vllm/blob/d2bdd1e08c138ca69938d6040d21c26886e85ea8/vllm/models/qwen4_exp/nvidia/ngram_embedding.py) · [Linux AIO reader](https://github.com/yeshuangtang-svg/vllm/blob/d2bdd1e08c138ca69938d6040d21c26886e85ea8/csrc/ple_aio.cpp) · [RFC #66467](https://github.com/vllm-project/vllm/issues/66467)

## How much time does the full patch save?

![Median cold 128K TTFT was 13.39 s on main, 7.24 s on #66941, 6.05 s with prefetch alone and 5.70 s with background packing.](figures/latency.svg)

All configurations used **asynchronous request scheduling**. We compared upstream main (`0de17f47`), the full original #66941 (`781b1a78`, io_uring and overlapped reads enabled) and this patch in `packed` mode. Lower TTFT is better.

| Prompt | Main (ms) | Original #66941 (ms) | This patch, `packed` (ms) | Saved vs. main | Saved vs. #66941 |
|---|---:|---:|---:|---:|---:|
| 2K | 247.6 | 181.4 | 177.4 | 28.45% | 1.27% |
| 8K | 869.7 | 628.2 | 613.9 | 29.75% | 2.26% |
| 16K | 1717.5 | 1050.6 | 937.2 | 45.55% | 10.72% |
| 32K | 3416.3 | 1904.1 | 1588.1 | 53.57% | 16.30% |
| 64K | 6806.8 | 3644.9 | 2925.0 | 57.05% | 19.82% |
| 128K | 13387.5 | 7237.6 | 5702.3 | 57.43% | 21.39% |

At 32K, 64K and 128K, `packed` was faster in **18/18 pairs at each length against each baseline**. At 128K it saved 21.39% against #66941 (95% bootstrap interval 20.59%–22.03%).

> Each latency is the median of 18 measurements. We compute `100% × (1 − packed TTFT / reference TTFT)` for each pair and report the median. Dividing the two displayed medians can give a different result.

## How much does background packing contribute?

In the same build, `async` and `packed` both prefetch one chunk ahead with Linux AIO direct reads. **Only the CPU thread that packs the rows changes.** The PLE option `async` is independent of vLLM's asynchronous request scheduler.

![Intervals cross zero at 2K and 8K. Background packing saves 2.11%, 4.53%, 5.45% and 5.86% at 16K, 32K, 64K and 128K.](figures/packing.svg)

At 128K, TTFT fell from **6050.9 ms to 5702.3 ms**. The paired saving was 5.86% (95% interval 5.68%–6.51%). The 21.39% saving against #66941 already includes this effect.

<details>
<summary>Show the comparison with prefetch alone at each prompt length</summary>

| Prompt | Prefetch only (ms) | Prefetch and background packing (ms) | Saved vs. prefetch only | Faster pairs |
|---|---:|---:|---:|---:|
| 2K | 179.8 | 177.4 | -0.25% | 8/18 |
| 8K | 613.3 | 613.9 | -0.03% | 9/18 |
| 16K | 962.2 | 937.2 | 2.11% | 18/18 |
| 32K | 1664.3 | 1588.1 | 4.53% | 18/18 |
| 64K | 3090.6 | 2925.0 | 5.45% | 18/18 |
| 128K | 6050.9 | 5702.3 | 5.86% | 18/18 |

An earlier [experimental port to #66941](validation/README.md) kept its io_uring reader and added packing for full hits only. It saved 23.63% at 128K (10/10 faster pairs). We report that implementation and run separately.

</details>

## Follow-up experiment on skipping padded PLE rows

A CUDA Graph can run a 4,097-token prompt in an 8,192-position buffer. The unused tail can contain row IDs from a previous request. We adapted the live-row idea from [Trosfy’s #54129](https://github.com/vllm-project/vllm/pull/54129) to vLLM’s disk-backed PLE path. The CPU gathers and copies only the scheduled positions. The GPU clears the tail without changing the graph shape.

**P28 prepares the next chunk. This separate experiment reduces work in the current chunk.** It is outside [PR #75914](https://github.com/vllm-project/vllm/pull/75914).

| Prompt or workload | P28 TTFT | P28 + live rows | Paired savings | Faster pairs |
|---|---:|---:|---:|---:|
| 4,096 tokens, exact fit | 257.7 ms | 257.3 ms | −0.18% | 5/12 |
| 4,097 tokens, padded to 8,192 | 400.4 ms | 331.1 ms | **16.87%** | 12/12 |
| 8,192 tokens, exact fit | 467.8 ms | 468.4 ms | −0.17% | 6/12 |
| Edit bursts, two requests at a time | 458.5 ms | 289.3 ms | **36.93%** | 12/12 |

Across 14 workloads on a separate revision, adding live-row staging to P28 saved **2.26%** (145/168 faster pairs). Restricting the comparison to groups where all four runs passed interference checks gave **1.67%** (131/154). These percentages apply to this workload mix only.

[Four-way comparison, patches and tests](live-rows/README.md) · [Per-group measurements](live-rows/results/pairs.csv) · [Recompute the results](live-rows/verify.py)

## When should you be cautious?

| Workload or constraint | Observations |
|---|---|
| Single-chunk prompts | With an 8192-token step budget, 2K and 8K prompts have no next chunk to prepare. Packing showed no consistent benefit. |
| Eight concurrent requests of mixed lengths | With cold pages, `packed` increased median paired TTFT by 2.88% against `async` and won 7/18 pairs. P95 rose from 1393.4 ms to 1453.7 ms. The interval for paired savings crossed zero. Retest at your production concurrency. |
| Repeating the same 128K prompt | On immediate replay, process reads were about 0 MiB on main, 17,415 MiB on #66941 and 17,427 MiB with this patch. Direct reads still consume SSD bandwidth. |
| Limited host memory | Packing an 8192-token BF16 chunk adds about 32 MiB of copies per rank, plus buffers for unique rows and indices. Schedule changes can waste prefetched work. |

### Correctness and limitations

- **Native HTTP serving showed output variation.** At 128K with cold pages, the first token matched both baselines in 18/18 runs. All eight tokens matched main in 18/18 and #66941 in 16/18. At 16K the first token matched each baseline in 9/18. Repeated runs on unmodified main also varied. These data do not isolate a single cause.
- **With QSA selection order fixed for diagnostics**, `packed` matched main on 11/11 continuations and 268 sets of row and logit digests. Both had perplexity **2.086331** over 76,782 prediction targets in 18 documents. The patch leaves QSA unchanged. This check cannot establish bitwise equivalence under native serving.
- **Regression tests.** The measured build passed 167 PLE tests and main passed 147. Each skipped one and failed the same two RDMA tests that require SM89+ on an A800. All 83 filesystem tests passed. [Test logs and controlled comparisons](validation/README.md)

## Reproduce the results

**Choose the revision first.** [Upstream PR commit `d2bdd1e`](https://github.com/vllm-project/vllm/commit/d2bdd1e08c138ca69938d6040d21c26886e85ea8) is based on `4ad0b86` and passed 20 pre-commit checks. The tables use the earlier build of `0de17f47` plus the [measured patch](p28-main.patch) (source tree `076f2ed5`). GPU benchmarks have not been repeated on the rebased revision.

Build vLLM from the selected source and set `MODEL` to the local checkpoint path. The command below enables background packing. See the [server launcher](acceptance/serve.py) for all benchmark flags.

```bash
vllm serve "$MODEL" --tensor-parallel-size 2 \
  --engram-config '{"disk_offload":true,"disk_direct_io":true,"disk_prefetch":"packed"}'
```

Direct I/O and prefetching are disabled by default. Replace `packed` with `async` to prefetch only. For the stock disk path, use just `{"disk_offload":true}`.

**Protocol.** We used the same two A800 80 GB GPUs, disabled prefix caching, kept native QSA and streamed eight greedy tokens. One server ran at a time. Across three rotations of startup order, each workload had two warmups and six measurements per rotation. The 1,296 measured batches comprised 2,880 requests with zero preemptions. We verified that the backing file pages were absent from the host page cache. SSD controller caches were uncontrolled. These measurements describe fixed-input latency. Production throughput requires separate testing.

From the repository root, verify the archived results and regenerate the figures without a GPU.

```bash
python -B verify.py
python -B figures/draw.py
```

[Benchmark protocol](acceptance/README.md) · [Paired timings](acceptance/results/pairs.csv) · [Statistics and intervals](acceptance/results/summary.csv) · [P95 and resource use](acceptance/results/metrics.csv) · [Full results](EXPERIMENTS.md) · [Code review guide](REVIEW.md) · [PR text](PR_BODY.md)

[Original Chinese documentation at publication](https://github.com/yeshuangtang-svg/vllm-ple-prefetch/tree/439ae6979e3053d6dbd54b956fe6b1d1d2eda3c2)
