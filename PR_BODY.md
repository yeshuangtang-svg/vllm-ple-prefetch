<!-- markdownlint-disable -->

### Motivation

When Qwen4Exp stores PLE weights on SSD, the serving thread restores token and head order after the reader fetches distinct rows. For example, the model needs `[W7, W3, W7, W9]` even though the reader only fetches rows `[3, 7, 9]`. This work repeats for every prompt chunk.

[Upstream main at 0de17f47](https://github.com/vllm-project/vllm/blob/0de17f47d85b047f4180db3d5ef06b12ae884fb5/vllm/models/qwen4_exp/nvidia/ngram_embedding.py) uses buffered reads. [#66464](https://github.com/vllm-project/vllm/pull/66464) adds batched direct reads. [#66941](https://github.com/vllm-project/vllm/pull/66941) prefetches the next chunk during GPU computation and restores row order on the serving thread.

**This patch moves row reordering (packing) to the CPU prefetch worker.** On a full match, the serving thread verifies the actual row IDs and copies one contiguous buffer per weight plane. The patch applies directly to upstream main. We also tested a separate, full-match-only adaptation of #66941 to measure packing with its existing reader.

### Modifications

#### Where does each implementation prepare the next chunk?

Read each column from top to bottom. The row below the version names shows what the CPU can overlap with GPU computation of chunk N. The next row shows what the CPU serving thread still does for chunk N+1. Both prefetch paths assume a full hit.

```mermaid
flowchart TD
    A["Upstream main"] --> A1["No PLE prefetch"]
    B["Original #66941"] --> B1["Worker: read via io_uring"]
    C["This patch (packed)"] --> C1["Worker: read via Linux AIO<br/>and restore row order"]
    A1 --> A2["Serving thread: buffered read<br/>and restore row order"]
    B1 --> B2["Serving thread: match IDs<br/>and restore row order"]
    C1 --> C2["Serving thread: verify IDs<br/>and copy packed rows"]
    A2 --> D["Transfer PLE rows to the GPU for chunk N+1"]
    B2 --> D
    C2 --> D
    classDef packing fill:#dcfce7,stroke:#15803d,color:#14532d
    class A2,B2,C1 packing
```

Green marks the step that turns `[W3, W7, W9]` into `[W7, W3, W7, W9]`. **#66941 moves the read off the serving thread. This patch also moves the reordering.** The diagram shows the configurations in the first results table.

#### Implementation details

- Add one-step lookahead for known prompt tokens on Qwen4Exp CUDA disk offload. Skip prediction on decode-only and draft-token steps. Direct I/O and prefetch are both off by default.
- With `disk_prefetch="async"`, the worker reads distinct rows and the serving thread restores their order. With `disk_prefetch="packed"`, the worker also restores row order. The serving thread checks a full match, prefix or suffix before copying, then matches other completed rows by ID.
- Discard unrelated unfinished predictions without waiting. Serve live rows through buffered I/O while the obsolete task drains.
- Provide an optional reader using Linux native asynchronous I/O (Linux AIO). It batches page-aligned direct reads without liburing. Grow the pool on demand up to 16 threads per process with 16 outstanding reads per thread. Retry the affected plane through buffered I/O on direct I/O errors. A truncated live row remains an error.
- Reuse vLLM's pinned host transfer helper. No scheduler, model-runner core, attention or QSA changes.

### Results

**End-to-end serving, cold host pages.** Streaming time to first token (TTFT) on the same two A800 80 GB GPUs, Qwen4-35B-A3B BF16, TP=2 and local NVMe. All three builds used asynchronous scheduling. The references are unmodified upstream main `0de17f47` and the full original #66941 `781b1a78` with io_uring and overlap enabled. The candidate is this patch on `0de17f47` with direct I/O and `disk_prefetch="packed"`.

| Prompt | Upstream main (ms) | Original #66941 (ms) | This patch, `packed` (ms) | Saved vs main | Saved vs #66941 |
|---|---:|---:|---:|---:|---:|
| 2K | 247.6 | 181.4 | 177.4 | 28.45% | 1.27% |
| 8K | 869.7 | 628.2 | 613.9 | 29.75% | 2.26% |
| 16K | 1717.5 | 1050.6 | 937.2 | 45.55% | 10.72% |
| 32K | 3416.3 | 1904.1 | 1588.1 | 53.57% | 16.30% |
| 64K | 6806.8 | 3644.9 | 2925.0 | 57.05% | 19.82% |
| 128K | 13387.5 | 7237.6 | 5702.3 | 57.43% | 21.39% |

At 32K, 64K and 128K, this patch was faster in **18/18 pairs against each reference** at each length. At 128K the paired median reduction vs #66941 was 21.39% (95% bootstrap interval 20.59–22.03%). Replaying the same 128K prompt immediately reduced the advantage over main to **43.39%** and yielded **21.20%** vs #66941.

**How much comes from packing?** Holding this patch's Linux AIO reader and one-step prefetch fixed, changing `async` to `packed` saved **4.53% at 32K and 5.86% at 128K** on cold pages. The other changes in the first table include reading and prefetch. The gains cannot be added.

**Keep packing opt-in.** It did not consistently help single-chunk prompts. With eight concurrent mixed-length requests on cold pages, switching from `async` to `packed` increased paired median TTFT by 2.88% (7/18 wins) and request P95 from 1393.4 to 1453.7 ms. Native HTTP outputs also varied across runs, including baseline repeats. See correctness below.

### Details

<details>
<summary>Immediate replay, packing ablation and I/O trade-offs</summary>

Immediate replay lets main reuse the host page cache. Both direct readers still access storage.

| Prompt | Upstream main (ms) | Original #66941 (ms) | This patch, `packed` (ms) | Saved vs main | Saved vs #66941 |
|---|---:|---:|---:|---:|---:|
| 2K | 181.5 | 181.8 | 178.4 | 1.67% | 2.19% |
| 8K | 621.0 | 627.1 | 616.3 | 0.64% | 1.92% |
| 16K | 1235.3 | 1050.9 | 939.8 | 24.24% | 10.48% |
| 32K | 2482.2 | 1904.0 | 1588.1 | 35.88% | 16.40% |
| 64K | 4974.2 | 3643.5 | 2925.5 | 40.88% | 19.66% |
| 128K | 10066.3 | 7235.1 | 5696.8 | 43.39% | 21.20% |

At 128K, median process reads on replay were approximately 0 MiB for main, 17,415 MiB for #66941 and 17,427 MiB for this patch. Faster TTFT comes with higher I/O demand than buffered main. Packing needs an extra host copy (32 MiB per rank per 8192-token BF16 chunk). A changed batch can waste prefetch work.

Cold-page ablation within this patch, changing only `disk_prefetch`:

| Prompt | This patch, `async` (ms) | This patch, `packed` (ms) | Saved vs `async` | Faster pairs |
|---|---:|---:|---:|---:|
| 2K | 179.8 | 177.4 | -0.25% | 8/18 |
| 8K | 613.3 | 613.9 | -0.03% | 9/18 |
| 16K | 962.2 | 937.2 | 2.11% | 18/18 |
| 32K | 1664.3 | 1588.1 | 4.53% | 18/18 |
| 64K | 3090.6 | 2925.0 | 5.45% | 18/18 |
| 128K | 6050.9 | 5702.3 | 5.86% | 18/18 |

With eight concurrent requests on immediate replay, `packed` was 2.21% slower than `async` by paired median. Request P95 increased from 1377.6 to 1506.4 ms. The paired intervals for both eight-request regressions include zero.

In a separate earlier experiment, we kept #66941's reader and added only full-match packing to a copy of #66941. It saved 18.07% at 32K and 23.63% at 128K vs original #66941 (10/10 pairs each). This experimental port was excluded from the end-to-end comparison. A common reader interface as discussed in [RFC #66467](https://github.com/vllm-project/vllm/issues/66467) would help reuse the packing logic.

</details>

<details>
<summary>Reproduction and scope</summary>

Use `--engram-config '{"disk_offload":true,"disk_direct_io":true,"disk_prefetch":"packed"}'` for this patch and change `packed` to `async` for its prefetch-only control. The tested tree is `076f2ed5c2485f6270af60bc8ae108d11126719a` on `0de17f47d85b047f4180db3d5ef06b12ae884fb5`. Original #66941 is `781b1a7880c5ff62db0ff0cc49a4b27a161acb55`.

Python 3.14.10, PyTorch 2.14.0+cu126, CUDA toolkit 12.8. Separate full builds completed before timing. PIECEWISE graphs, 8192 scheduled tokens, prefix caching off, native QSA, synthetic prompt IDs, greedy streaming of eight tokens. Two A800s held the same isolated 9 GiB sample each across service restarts. Inference never read this sample.

We ran one service at a time and rotated the launch order over three rounds, with two warmups and six measured repetitions per shape per round. We paired by round, input, repetition and cache phase. TTFT is the median of batch medians. Savings are the median of `100 × (1 − packed TTFT / reference TTFT)` over 18 matched pairs, which can differ from the ratio of displayed medians. Bootstrap intervals describe repeated timing on fixed inputs. Only three service rotations were performed.

We evicted only private shard copies and verified zero resident pages before each measured cold run. SSD controller caches were uncontrolled. We serialized the benchmark with a file lock and checked device traffic against process counters on a shared host. Two warmup pairs exceeded the write threshold and were repeated. No timed batches were excluded. We recorded 1,296 measured batches, 2,880 requests and zero preemptions. These are latency results, not production throughput estimates.

The acceptance bundle includes launch scripts, input generation, per-request timings and output IDs, run metadata and paired summaries. Run `python -B score.py --check` in the acceptance directory to verify the raw data and regenerate the statistics in memory.

</details>

<details>
<summary>Correctness and tests</summary>

**Native HTTP results from this run.** On cold pages at 128K, the first token matched in 18/18 pairs for each reference. All eight tokens matched in 18/18 vs main and 16/18 vs #66941. At 16K the first token matched in only 9/18 vs main, 9/18 vs #66941 and 6/18 vs `async`. Repeating the identical 16K input on unmodified main across cold and replay runs produced token 62 in 21/36 requests and token 13 in 15/36. At concurrency eight, first tokens matched in 127/144 vs main and 111/144 vs #66941 on cold pages. These runs do not isolate the cause. We make no claim of native bitwise equivalence.

**Earlier controlled checks on the same patch.** With a diagnostic stable QSA selector, this patch in `packed` mode matched 11/11 continuations and all 268 host-row and logit hashes against main. Across 18 texts (76,782 targets), all per-text NLL digests matched. Both upstream main and this patch in `packed` mode achieved PPL 2.086331. Compared with original #66941, the full-match adaptation matched 25/25 continuations and 326/326 host-row and logit hashes. Replaying the 2/4/8-request mixes in fixed order with async scheduling and the stable selector matched all 14 continuations and 58 rank-step host-row and logit hashes between `async` and `packed` in this patch.

Native QSA remains unchanged. Earlier forced-history controls matched all 68 host/device row checks but showed different logits, including on main repeats.

Both delayed-worker test cases failed on the previous draft and passed on this revision. Fault injection covered partial submissions and resource failures. Four concurrent callers completed 60 direct gathers, including 20 recoveries after EOF errors.

```text
python -m pytest --timeout=60 --tb=short -q tests/models/qwen4_exp/test_ple.py -k does_not_wait_for_obsolete_io
previous draft: 2 failed, 168 deselected, 1 warning in 19.78s
candidate: 2 passed, 168 deselected, 1 warning in 3.03s

python -m pytest --timeout=240 --tb=short -q tests/models/qwen4_exp/test_ple.py
main: 2 failed, 147 passed, 1 skipped, 2 warnings in 133.94s (0:02:13)
candidate: 2 failed, 167 passed, 1 skipped, 2 warnings in 144.41s (0:02:24)

python -m pytest --timeout=240 --tb=short -q tests/v1/kv_offload/tiering/test_fs_tier.py
83 passed in 41.39s
```

The full candidate build and pre-commit passed locally. Both revisions failed the same two RDMA graph tests (SM89+ required, A800 is SM80). The hardware-specific skip remains. No new failures in these suites.

OpenAI Codex assisted with implementation, tests, experiment analysis and drafting. Upstream CI has not run.

</details>

---

<details>
<summary>Pull Request Checklist</summary>

- [x] I used vLLM's `/pr-checklist` skill.
- [x] AI assistance was used during the creation of this PR.
- [ ] **Design Fit** Confirm the preferred reader boundary with the authors of #66464 and #66941.
- [ ] **Testing and Validation** Confirm hardware coverage and review raw evidence.
- [ ] **Code Quality and Style** Complete the author's review of each changed line.
- [ ] **Pull Request Contents** Attach the sanitized evidence and confirm the signed source commit.

</details>
