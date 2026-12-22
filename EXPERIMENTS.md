# Disk-backed PLE prefetch and background packing

[Illustrated overview](README.md) · [vLLM PR #75914](https://github.com/vllm-project/vllm/pull/75914) · [Follow-up on graph padding](live-rows/README.md)

**The goal is to reduce time to first token for long prompts.** The BF16 PLE table for Qwen4-35B-A3B occupies about 38.15 GiB. Keeping it on SSD frees GPU memory, but each prefill chunk needs its rows. Even if the next chunk has already been read, the inference thread must restore deduplicated rows to token and head order. This patch moves that work to the CPU prefetch worker. The original experiment was called P28.

[PR text](PR_BODY.md) · [Review guide](REVIEW.md) · [Measured patch](p28-main.patch) · [Reproduction](acceptance/README.md) · [Earlier port and correctness checks](validation/README.md) · [History](history/README.md)

> This appendix preserves the measured revisions. The submitted version uses a newer main revision, as explained in the overview. The setup uses two A800 GPUs, BF16, TP=2 and local NVMe. Positive savings mean faster, negative values mean slower.

**At 128K with cold pages, TTFT fell from 13.39 s on main and 7.24 s on the full #66941 to 5.70 s with this patch.** Paired savings were 57.43% and 21.39%, respectively. With the same reader and asynchronous prefetch, moving packing to the worker saved 5.86%.

## Final benchmark with asynchronous serving on the same GPUs

We rotated three independently built versions serially on one A800 pair with asynchronous scheduling. The first table compares unmodified main (`0de17f47`), the full #66941 (`781b1a78`, read overlap enabled) and `packed` on the same main base (tree `076f2ed5`). We also ran the patch in `async` mode to isolate packing. Take median request TTFT within each batch, then the median across batches. Savings are the median of `100% × (1 − patch TTFT / reference TTFT)` over 18 pairs.

### First read with cold pages

| Prompt | Main (ms) | Original #66941 (ms) | Patch `packed` (ms) | Saved vs. main | Saved vs. #66941 |
|---|---:|---:|---:|---:|---:|
| 2K | 247.6 | 181.4 | 177.4 | 28.45% | 1.27% |
| 8K | 869.7 | 628.2 | 613.9 | 29.75% | 2.26% |
| 16K | 1717.5 | 1050.6 | 937.2 | 45.55% | 10.72% |
| 32K | 3416.3 | 1904.1 | 1588.1 | 53.57% | 16.30% |
| 64K | 6806.8 | 3644.9 | 2925.0 | 57.05% | 19.82% |
| 128K | 13387.5 | 7237.6 | 5702.3 | 57.43% | 21.39% |

At 32K, 64K and 128K, the patch won 18/18 pairs against each reference. The 128K paired bootstrap 95% interval against #66941 was 20.59%–22.03%. The three rotations repeat the same inputs, so intervals reflect timing variation for those inputs only.

### Immediate replay of the same input

| Prompt | Main (ms) | Original #66941 (ms) | Patch `packed` (ms) | Saved vs. main | Saved vs. #66941 |
|---|---:|---:|---:|---:|---:|
| 2K | 181.5 | 181.8 | 178.4 | 1.67% | 2.19% |
| 8K | 621.0 | 627.1 | 616.3 | 0.64% | 1.92% |
| 16K | 1235.3 | 1050.9 | 939.8 | 24.24% | 10.48% |
| 32K | 2482.2 | 1904.0 | 1588.1 | 35.88% | 16.40% |
| 64K | 4974.2 | 3643.5 | 2925.5 | 40.88% | 19.66% |
| 128K | 10066.3 | 7235.1 | 5696.8 | 43.39% | 21.20% |

Median process reads at 128K on replay were about 0 MiB on main, 17,415 MiB on #66941 and 17,427 MiB with the patch. Both direct readers still access storage, trading extra SSD traffic for latency. The cold condition controls Linux file pages only. SSD controller caches may still affect measurements.

### Background packing alone with cold pages

| Prompt | Prefetch only (ms) | Prefetch and packing (ms) | Saved vs. prefetch only | Wins |
|---|---:|---:|---:|---:|
| 2K | 179.8 | 177.4 | -0.25% | 8/18 |
| 8K | 613.3 | 613.9 | -0.03% | 9/18 |
| 16K | 962.2 | 937.2 | 2.11% | 18/18 |
| 32K | 1664.3 | 1588.1 | 4.53% | 18/18 |
| 64K | 3090.6 | 2925.0 | 5.45% | 18/18 |
| 128K | 6050.9 | 5702.3 | 5.86% | 18/18 |

Both modes use this patch's Linux AIO reader and one-step prefetch. Only `disk_prefetch` changes. Single-chunk prompts (≤8K) showed no consistent gain. At 128K packing saved 5.86% (95% interval 5.68%–6.51%). This effect is included in the full comparison.

### Mixed requests and correctness limits

| Concurrency | Main (ms) | Original #66941 (ms) | Patch `packed` (ms) | Saved vs. main | Saved vs. #66941 | Saved vs. `async` |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 1183.7 | 768.4 | 880.7 | 41.28% | 8.19% | 2.63% |
| 4 | 1996.7 | 1477.4 | 1291.4 | 30.59% | 7.61% | 4.72% |
| 8 | 1370.6 | 1078.7 | 1121.7 | 19.37% | 2.91% | -2.88% |

The mixed table uses cold pages. At concurrency eight, `packed` beat `async` in only 7/18 pairs and request P95 rose from 1393.4 ms to 1453.7 ms. On immediate replay the paired slowdown was 2.21% and P95 rose from 1377.6 ms to 1506.4 ms. Both intervals crossed zero. We recommend leaving packing off by default. With variable arrivals, the ratio of batch medians can move in the opposite direction from median paired savings.

**Native HTTP outputs varied.** At 128K cold, all three references matched the first token in 18/18 runs. All eight tokens matched main in 18/18 and #66941 in 16/18. At 16K cold, the first token matched main and #66941 in 9/18 each and prefetch alone in 6/18. Main also varied across 36 cold reads and replays of the same 16K input. Token 62 appeared first 21 times and token 13 appeared first 15 times. At concurrency eight with cold pages, first tokens matched main in 127/144 and #66941 in 111/144. These results cannot isolate a single cause or establish native bitwise equivalence.

Across 1,296 measured batches and 2,880 requests, all 12 service runs recorded zero preemptions. Disk locking and traffic checks identified two affected warmup pairs, which we reran. All measured batches stayed within the thresholds. GPUs 4 and 5 ended at 0 MiB and 0%. [Records and verification](acceptance/README.md) · [95% intervals and agreement](acceptance/results/summary.csv) · [P95 and resources](acceptance/results/metrics.csv) · [Final state](acceptance/results/released.csv)

## 1. What do the five implementations do?

| Implementation | Raw label | SSD reads | Who restores row order? |
|---|---|---|---|
| [Upstream main](https://github.com/vllm-project/vllm/blob/0de17f47d85b047f4180db3d5ef06b12ae884fb5/vllm/models/qwen4_exp/nvidia/ngram_embedding.py) | `main` here, `bare_warm` and `bare_cold` in older synchronous runs | Buffered on demand | CPU inference thread |
| [Patch](p28-main.patch) with prefetch only | `async` | Linux AIO direct reads one chunk ahead | CPU inference thread |
| **Patch with background packing** | `packed` | Linux AIO direct reads one chunk ahead | Worker packs. Inference thread verifies full or prefix/suffix matches and handles remaining rows. |
| [Original #66941](https://github.com/vllm-project/vllm/pull/66941) | `pr` | io_uring direct reads one chunk ahead | CPU inference thread |
| [Experimental port to #66941](validation/port.py) | `port` | Same io_uring reader as #66941 | Worker packs. Direct copy requires a full row-ID match. |

Linux AIO and io_uring are asynchronous disk interfaces in the Linux kernel. **Reading** fetches weights from SSD. **Packing** restores the model's order after deduplication. The foreground is the CPU inference thread that needs the weights to proceed. A background worker can prepare the next chunk while the GPU computes the current one.

We applied [p28-main.patch](p28-main.patch) to upstream main `0de17f47`. The `async` and `packed` modes share that patch. A separate experiment uses #66941 at `781b1a78` as its baseline. The `port` variant is experimental. The submitted vLLM patch has no dependency on #66941.

### Workflow in `packed` mode

```mermaid
flowchart LR
    A[Known next prompt chunk] --> B[Compute row IDs with the model hash]
    B --> C[Deduplicate and read SSD rows in the worker]
    C --> D[Pack weights in predicted order]
    E[GPU processes current chunk] --> F[Check actual row IDs for the new step]
    D --> F
    F -->|Full match| G[Copy contiguous rows]
    F -->|Partial match| H[Copy verified spans and read missing rows]
    F -->|Stale and in flight| I[Ignore stale result and read requested rows]
    G --> J[Use existing device staging and compute]
    H --> J
    I --> J
```

For predicted row IDs `[7, 3, 7, 9]`, the reader fetches only `[3, 7, 9]`. The worker packs `[W7, W3, W7, W9]`. The next step still verifies the actual IDs. The CPU never guesses future generated tokens. Pure decode skips next-chunk prediction.

## 2. Earlier asynchronous ablations, including the experimental port to #66941

<details>
<summary>Show the 10-pair GPU swap tests, separate from the 18-pair same-device benchmark above</summary>

Both experiments enabled asynchronous scheduling, streaming HTTP and explicit token IDs. We disabled prefix caching and generated eight greedy tokens. We measured five pairs per GPU assignment, ten per input. The displayed time is the median of batch medians, from HTTP submission to the first token.

We computed `100% × (1 − candidate TTFT / reference TTFT)` per pair and took the median of ten pairs. Dividing the displayed medians can produce a different percentage.

### 2.1 What does packing add to prefetch alone?

Both use the same patch and Linux AIO reader to prefetch the next chunk. Only `disk_prefetch` changes from `async` to `packed`.

| Prompt | Prefetch only `async` (ms) | Background packing `packed` (ms) | Saved vs. `async` | Wins |
|---|---:|---:|---:|---:|
| 32K | 1696.8 | 1626.7 | **4.62%** | 10/10 |
| 128K | 6235.4 | 5705.1 | **8.32%** | 10/10 |

### 2.2 What does full-hit packing add to the original #66941?

Both variants use #66941's io_uring reader and prefetch logic. The [experimental port](validation/port.py) packs weights in predicted order and copies them directly on a full row-ID match. It excludes the patch's partial reuse.

| Prompt | Original #66941 (ms) | #66941 + full-hit packing (ms) | Saved vs. original #66941 | Wins |
|---|---:|---:|---:|---:|
| 32K | 2104.7 | 1713.6 | **18.07%** | 10/10 |
| 128K | 8003.9 | 6106.2 | **23.63%** | 10/10 |

Before and after swapping GPUs, savings were 18.08% and 18.07% at 32K, and 23.43% and 23.77% at 128K. **The 23.63% measures full-hit packing added to #66941 against the original #66941.** Comparing across tables changes both the reader and surrounding code. These experiments cannot rank the I/O APIs in isolation. Do not add the percentages.

[Separate CPU timings](evidence/profile.csv) · [Paired savings](validation/results/pairs.csv) · [Request TTFT](validation/results/requests.csv) · [GPU swaps, P95 and agreement](validation/results/summary.csv) · [Port script](validation/port.py)

### Mixed requests

Concurrency is the number of simultaneous requests in the batch (2, 4 or 8). See [input lengths](validation/README.md). P95 uses all measured requests, while the TTFT column summarizes batch medians.

Each arrow runs from reference to candidate. A first-token match means both versions generated the same first token for a given input slot.

| Reference → candidate | Concurrency | Median batch TTFT (ms) | Paired savings | Wins | Request P95 (ms) | First-token matches |
|---|---:|---:|---:|---:|---:|---:|
| Original #66941 → #66941 with full-hit packing | 2 | 1023.8 → 1124.1 | +3.05% | 6/10 | 1475.4 → 1495.3 | 20/20 |
| Original #66941 → #66941 with full-hit packing | 4 | 1738.7 → 1519.9 | +12.99% | 6/10 | 1997.0 → 2074.4 | 40/40 |
| Original #66941 → #66941 with full-hit packing | 8 | 1059.8 → 1029.2 | +5.71% | 7/10 | 1427.8 → 1606.9 | 73/80 |
| Patch `async` → `packed` | 2 | 1133.8 → 1075.4 | +7.49% | 7/10 | 1307.7 → 1275.0 | 20/20 |
| Patch `async` → `packed` | 4 | 1563.9 → 1248.0 | +12.34% | 6/10 | 1971.0 → 1937.6 | 40/40 |
| Patch `async` → `packed` | 8 | 1003.6 → 1019.2 | -2.77% | 4/10 | 1472.7 → 1591.6 | 67/80 |

**The eight-request results support keeping packing off by default.** Request P95 increased in both experiments. Switching this patch from `async` to `packed` increased paired batch TTFT by 2.77%. Results at two and four requests varied too. For example, adding full-hit packing to #66941 at concurrency four saved −4.82% and +22.60% before and after swapping GPUs. Each workload repeated a single input set while CPU builds were active. Multi-tenant throughput remains untested.

</details>

## 3. Historical comparisons against main and the original #66941

**These results use an earlier patch and synchronous scheduling.** Main was `28813522` and #66941 was `781b1a78`. The [historical patch](evidence/previous-p28.patch) produced tree `1ebd407d` before the changes to stale work and pinned transfers. Savings include direct I/O, prefetch and packing. The first table in the overview reports the newer asynchronous comparison with unmodified main.

| Prompt | Warm main (ms) | Original #66941 (ms) | Earlier patch (ms) | Saved vs. main | Saved vs. #66941 |
|---|---:|---:|---:|---:|---:|
| 8K | 760.0 | 670.5 | 656.3 | 15.15% | 5.63% |
| 32K | 3101.4 | 2163.0 | 1664.6 | 46.00% | 22.77% |
| 128K | 12534.1 | 8311.3 | 5869.7 | 53.23% | 29.29% |

At 32K and 128K the patch won 12/12 pairs against each reference. Main used immediate replay after a cold request. Both other modes used direct reads. Pairs matched input, physical GPUs and repetition across rotations, about 69 minutes apart for main and 11 minutes apart for #66941. At 8K, a single prefill chunk leaves no opportunity for cross-chunk packing.

<details>
<summary>Show cold reads, same-reader ablations, regressions and CPU timings</summary>

| Change | 32K | 128K | Interpretation |
|---|---:|---:|---|
| Cold main → earlier patch | 4748.9 → 1664.6 ms | 18140.8 → 5869.7 ms | Full-path paired savings of 64.60% / 67.66% |
| Cold buffered reads plus one-step prefetch | +17.58% | +20.88% | Asynchronous reads can reduce waits. |
| Add packing to cold buffered prefetch | −1.15% | −0.63% | No demonstrated incremental gain. |
| Add packing with identical Linux AIO direct reads | 1746.5 → 1622.6 ms | 6415.8 → 5817.6 ms | Separate AB/BA experiment saved 7.14% / 9.45%, both 10/10 wins. |
| Cumulative CPU work after waiting, per request per rank | 129.8 → 21.2 ms | 622.6 → 111.1 ms | Separate instrumentation. These times do not translate directly into TTFT savings. |

[420 records](evidence/requests.csv) · [Pairs](evidence/pairs.csv) · [Summary](evidence/summary.csv) · [Reproduction](evidence/REPRO.md)

</details>

## 4. Controlled correctness checks and costs

| Check | Result |
|---|---|
| `packed` vs. main `0de17f47`, fixed QSA order | 11/11 continuations, 268/268 host row digests and 268/268 logit digests matched. |
| `packed` vs. main, 18 real documents and 76,782 targets | Both had mean NLL 0.735407 and PPL **2.086331**. Per-document NLL digests and continuations matched on 18/18. |
| Full-hit packing on #66941 vs. original #66941, fixed QSA order | 25/25 continuations and 326/326 host row and logit digests matched, including three mixed workloads. |
| `async` vs. `packed`, asynchronous scheduling with fixed submission and QSA order | Across batches of 2, 4 and 8, all 14/14 continuations and 58/58 host row and logit digests matched. |
| Earlier concurrent HTTP with native QSA (10 pairs) | At concurrency eight, first tokens matched in 67/80 requests for `async` vs. `packed` and 73/80 for original #66941 vs. full-hit packing. First tokens matched at other shapes but eight-token sequences could differ. |

At concurrency eight the reference itself produced multiple first tokens for some slots across repetitions. Fixing order helps check weight rows, but cannot attribute all live differences to QSA. [HTTP records](validation/results/) · [Main comparison](validation/results/stable-summary.csv) · [#66941 comparison](validation/results/cross/stable-summary.csv) · [Ordered mixed batches](validation/results/ordered/stable-summary.csv)

- The fix prevents a stale prefetch already in flight from blocking unrelated requests. Both slow-read cases failed before the change and passed after it. A matching prediction can still wait for required data.
- Each process grows to 16 reader threads on demand, each with up to 16 outstanding I/Os. At 8192 BF16 tokens, the ordered copy adds about 32 MiB per rank plus unique rows and indices. Direct I/O bypasses the page cache and can hurt warm workloads.
- The [real O_DIRECT stress test](validation/stress.txt) covered 60 concurrent calls and 20 expected short reads. [Simulated failures](validation/faults.txt) covered initialization, thread creation, partial submission, event errors and recovery.

### Local regression tests for the measured build

[Main](validation/results/base15-tests.txt) passed 147 tests and the [fully rebuilt candidate](validation/results/upstream-tests.txt) passed 167. Both skipped one test and failed the same two RDMA cases requiring SM89+ on SM80 A800 GPUs. The candidate passed 83/83 [filesystem tests](validation/results/upstream-fs.txt). [Build excerpt](validation/results/build-excerpt.txt) · [Before](validation/results/before.txt) · [After](validation/results/after.txt) · [Pre-commit](validation/results/lint2.log) · [Final GPU state](validation/results/gpu-after.csv)

**Review background packing as an opt-in feature.** Both readers benefited on long prompts. Consider reusing an existing reader interface. Mixed-request tail latency, native output variation and hardware coverage remain limitations. For upstream checks, see [PR checks](https://github.com/vllm-project/vllm/pull/75914/checks).

## 5. Usage and reproduction

**Apply and build the patch first.** Both new options default to off. Start with local comparisons on long, multi-chunk prompts.

```bash
vllm serve "$MODEL" --tensor-parallel-size 2 \
  --engram-config '{"disk_offload":true,"disk_direct_io":true,"disk_prefetch":"packed"}'
```

Switch `packed` to `async` to isolate the effect of packing. Use only `{"disk_offload":true}` for the stock disk path. [Full asynchronous benchmark](acceptance/README.md) · [Controlled diagnostics and experimental port](validation/README.md).

```bash
python -B verify.py
```

## 6. Earlier experiments

| Question | Start here |
|---|---|
| How much host memory does SSD placement save? | [Three placements, ten runs](history/storage/measurements.csv) |
| Why can reads fall by over 90% while latency barely changes? | [Cross-request and KV hits](history/storage/paired.csv) |
| Which approaches did we drop? | [P01–P31 and historical comparisons](history/README.md) |
| Does precomputing row IDs on the CPU help? | [Four P30 controls](history/p30_1217b/summary.csv) |
| Does span reuse help mixed batches? | [540 historical P31 pairs](history/p31_1217/aggregate.csv) |
| How can I recompute savings from individual responses? | [770 batches, 3,640 requests and verifier](history/final9/README.md) |

[p28-main.patch](p28-main.patch) is the nine-file patch used for measurement. See the [upstream diff](https://github.com/vllm-project/vllm/pull/75914/files) for the submitted revision. This repository includes earlier experiments, diagnostics and the draft PR. It excludes weights, private corpora and credentials.
