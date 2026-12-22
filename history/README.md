# From PLE placement to background packing

[Overview](../README.md) · [Patch validation](../validation/README.md) · [Synchronous scheduling records](../evidence/requests.csv)

P numbers identify experiments. We retested some ideas on multiple revisions. Positive savings mean less time than the reference, negative savings mean a slowdown. Do not add percentages across runs. The dual-A800 comparisons exclude consumer GPU ports.

## 1. When does SSD storage make sense?

Early tests ran the model on one GPU and used a second to compare PLE placement. Moving the BF16 table off the second GPU reduced its memory use from 38.56 to 0.40 GiB. Host-resident weights used about 40.34 GiB of process RSS. On-demand SSD reads used about 2.23 GiB, excluding the OS file cache. At 4,096 input tokens, median TTFT was 2.82 s for GPU memory, 3.09 s for host memory, 3.28 s for cold SSD pages and 2.98 s for warm pages. Decode stayed near 88–89 tokens/s. [Ten runs](storage/measurements.csv) · [Summary](storage/summary.json)

**Trade-off.** SSD storage frees memory. Long prompts can repeatedly stall on random reads, so later experiments prepared the next chunk on the CPU while the GPU worked.

## 2. Reducing wait time and read volume

These early results come from local ports and engine replays. B5 implements the core idea of #66941 locally. Only later benchmarks ran the full upstream server. P01 and P02 report buffer capacity alone.

| Experiment | Approach | Findings |
|---|---|---|
| P01 / P02 | Adaptive ring window and fixed double buffering | Relative to full staging, slot capacity fell 75% / 87.5% and batch time rose 0.29% / 0.21%. A small window sufficed. |
| P03 | Merge requests for the same page within a batch | Saved 8.20% vs. per-request reads, 3.01% slower than B5. |
| P04 / P05 | Direct reads for the next window and streaming prefetch | Saved 9.913% / 9.945% vs. B5. |
| P06 / P07 | Deduplicate within chunks and reuse across chunks | Saved 9.912% / 9.941% vs. B5, close to P04. |
| P15 | Reuse snapshots by row ID across requests | Across 1,400 pairs, process reads fell 92.23%. Batch time fell 1.46%, or 0.88% including estimated table construction. |
| P16 | Combine batch deduplication and historical reuse | Process reads fell 93.15% and batch time fell 0.59%. |
| P17 | Reuse rows only in the suffix after a KV hit | Across 60 hit pairs, process reads fell 93.72% and batch time fell 0.19%. |
| P18 | Publish results in the background per step | Saved 16.51% vs. the old local path and an additional 0.27% vs. joint deduplication. |
| P19 / P20 | Prefetch at arrival and test shared prefixes | Replay saved 7.22% / 7.15%. Further compression showed no speedup. |

[Early pairs](storage/engineering_pairs.csv) · [Summary](storage/engineering_summary.csv) · [Reuse and caching](storage/paired.csv) · [Implementation](storage/)

Process read counters do not measure physical NAND reads. When GPU computation already hides I/O, reducing bytes read may leave user-visible latency unchanged.

## 3. Which serving experiments changed the design?

| Experiment | Approach | Findings |
|---|---|---|
| [P21–P24](transfer/) | Pinned buffers, broadcast, sharding and GDS probes | The three transfers saved 0.79%, 0.51% and 0.62% vs. copy. Only 42/136 configurations completed. A missing GDS driver prevented direct-path measurements. |
| [P25 / P26](transfer/measurements.csv) | Read ahead, stagger prefetch and reuse the tail | Staggered reads helped. Tail reuse saved only 0.05%. |
| [P27](lab2729/aggregate.csv) | Select a policy from the input and scheduler budget | Staggering saved 8.01% in batch time, but 25 of 131 configurations slowed by over 2%. V2 raised TTFT 23.71% in real serving, so we paused it. |
| [P28](lab2729/per_config.csv) | Pack unique rows in predicted token order and allow partial reuse | Offline batch savings reached 0.57% for background reads, 1.60% for packing and 3.03% for partial reuse. |
| [P29](lab2729/aggregate.csv) | Loopback HTTP adapter | Adaptive selection and packing saved only 0.12% and 0.26%. We moved to real vLLM serving. |
| [P30](p30_1217b/summary.csv) | GPU hashing, per-chunk CPU hashing, full CPU hashing and GPU hash bypass for pure prefill | 192 timed runs across four modes. Full bypass saved −0.094% vs. P28 at 128K, winning 4/12 pairs. |
| [P31](p31_1217/aggregate.csv) | Reuse per-request spans in mixed batches | Saved 1.91% TTFT vs. P28, winning 414/540 pairs. The 510 pairs with actual mixed steps saved 2.06%. Current patch results exclude this prototype. |

[Follow-up policies](followup_3031/) · [Native P28](native_3233/p28.patch) · [Isolated SSD tests](accept_p28_1217/paired.csv) · [Dual-GPU CPU breakdown](closeout_p28_1217/paired_cpu.csv) · [Numerical checks](closeout_p28_1217/equivalence.csv) · [Historical P28 + P31 patch](p31_native_1218/p28-p31.patch)

## 4. Why do results vary across runs?

These runs used real streaming requests. Check the reference and active reader for each row. Early candidate D reused request spans. Standalone P28 later dropped general span matching.

| Run | Workload | Saved vs. full #66941 direct reads | Saved vs. same-build prefetch only | Interpretation |
|---|---|---:|---:|---|
| [Standalone buffered reads](flashple_serve_1218/savings.csv) | Cold short / long | −23.73% / −38.17% | +2.05% / −0.80% | Buffered reads can outweigh CPU savings. |
| Same run | Warm short / long | −3.91% / +0.68% | +1.61% / +0.08% | Page residency matters. |
| [Linux AIO added](flashple_direct_1218/savings.csv) | Long, D vs. Bdirect and D vs. C | +13.37% | +3.63% | 50 and 25 pairs respectively. |
| [Standalone P28](flashple_accept7_1218/savings.csv) | Short / long | +7.47% / +13.98% | −0.24% / +3.00% | Longer prompts benefited more. |
| [770-batch integration](final9/savings.csv) | Short / long | +6.44% / +15.79% | −2.35% / +4.06% | 20 server starts and 3,640 requests. |
| Same run | 32K / 128K | +17.23% / +22.38% | +4.75% / +6.91% | 10 pairs each. Short prompts do not justify enabling packing by default. |
| [Synchronous retest](../evidence/summary.csv) | 32K / 128K | +22.77% / +29.29% | +7.14% / +9.45% | Columns come from separate rotations and ablations. |

**Verify the historical snapshot.** In [final9](final9/README.md), run `python -B verify_results.py` to check SHA-256, individual responses, paired results and quality records. Other directories contain selected CSVs, measurement scripts and patches with original IDs and baselines. Older scripts depend on their own source trees, models and environments. Use the [validation guide](../validation/README.md) for the current build. Historical cleanup and scheduling scripts are for audit only.
