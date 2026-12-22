# Two-GPU validation of the integrated P28 patch

[Trial summary](trials.csv) · [Pairs](pairs.csv) · [Intervals](savings.csv) · [Correctness](quality.csv) · [Regression comparison](ci_report.json) · [Measured patch](p28-vllm.patch) · [Offline verification](verify_results.py)

On 2026-12-19 we ran streaming HTTP with Qwen4-35B-A3B BF16, TP=2, two 80 GB A800 GPUs and SSD storage. Across 20 server starts, 770 measured batches and 3,640 requests, 747 batches passed additional disk-read and GPU occupancy filters. We detected no preemptions or I/O fallbacks. Both GPUs ended at 0 MiB and 0% utilization.

| Workload | P28 TTFT | Saved vs. cold main | Saved vs. warm main | Saved vs. full #66941 | Saved vs. same-build async | Wins vs. async |
|---|---:|---:|---:|---:|---:|---:|
| Short prompts | 585 ms | 32.11% | 14.81% | 6.44% | −2.35% | 26/60 |
| Long prompts | 2,074 ms | 54.53% | 33.42% | 15.79% | 4.06% | 44/50 |
| Single 32K | 1,605 ms | 57.41% | 37.04% | 17.23% | 4.75% | 10/10 |
| Single 128K | 5,762 ms | 60.15% | 44.08% | 22.38% | 6.91% | 10/10 |

**Keep background packing opt-in for long, multi-chunk prompts.** The direct reader deduplicates row IDs. P28 packs the rows in predicted token order, then the consumer verifies IDs and reuses matches. Same-build 95% intervals were 1.58%–6.32% for long requests and −8.87%–1.67% for short ones. After filtering interference, short requests saved +0.38%. The comparison with full #66941 also includes version and reader differences.

## How to read this run

- A is main `9d96fcd5`. F adds buffered prefetch and packing to that revision. Both ran with cold file pages followed by immediate warm replay. We checked separate shard copies with fadvise and mincore. SSD firmware caches were uncontrolled. Bdirect is the complete [#66941](https://github.com/vllm-project/vllm/pull/66941) at `781b1a78` with io_uring and prefetch. C and P use the same patch on `9d96fcd5` and Linux AIO direct reads, changing only `disk_prefetch` from `async` to `packed`. P31 was absent and production QSA unchanged. Results apply to the pinned revision only.
- We reversed the startup order in the second rotation. Each workload ran two warmups and five measurements per rotation. Match by input hash, workload, rotation and repetition. Take median TTFT per batch, then the median of `100 × (1 − candidate / reference)` across pairs. We used 2,500 bootstrap resamples stratified by workload and group for the 95% intervals. Concurrent arrival times can vary. See `perf9.py` for filters. Short workloads used a 1024-token budget and 512-token chunks. Long workloads used 8192 and threshold 0. See each server's `command.json` and `jobs.json`.
- Timed runs used native QSA. Serial HTTP matched main on 37/37 requests and 520/520 tokens, and full #66941 on 16/37 sequences and 373/520 tokens. We compared speeds at equal output lengths. Cross-version quality equivalence remains unproven. Stress probes covered 87 normal requests and 12 client disconnects. Server-side resource reclamation was not independently verified.
- Deterministic Top-K diagnostics matched on 11/11 requests. We injected EIO on the first direct read at 32K and 128K. Both ranks fell back and matched. Native QSA matched 11/11 first tokens and 7/11 eight-token sequences. Weight bytes matched for 222/222 rank steps with identical IDs. Forced continuations matched another 68/68 rank steps, though Top-K indices and logits still differed. Main also varied across repeats. The cause remains unresolved. We retained the failing `compare` and `forced` statuses.
- Three targeted suites totaled 530 passes, 36 failures and 90 skips on main, versus 543 passes, 36 failures and 90 skips on the patch. All 13 new tests passed. Reruns showed no new failures. Some paths require hardware features unavailable on the A800. Full upstream CI remains unverified. We rebuilt the filesystem extension separately and reused unchanged CUDA extensions built at `afee139e`.

## Recompute and reproduce

Run `python -B verify_results.py` here with the standard library. It verifies SHA-256, recomputes pairs from response times and checks both ranks' row hashes, injected failures and test reports. Success confirms archive consistency. Strict native equivalence still fails.

For single requests, adapt the [server command](r1_long_P/command.json) to your checkpoint, interpreter and port. Verify inputs with `bench.py --check`. In a separate directory, run `async` then `packed` in rotation 1 and reverse the order in rotation 2. Use `python bench.py --mode MODE --block ROTATION` for each run and finish with `python bench.py --score`. The model alias is `plelab` and the loopback port is 8000. This script covers the single-request subset. Check that `fs_io_C.read_ple_rows` imports after building.

The full queue scripts assume the original relative layout, external model and corpus, `toolchain.sh` and earlier run directories. Do not launch queues or cleanup scripts inside the archive. Paths, ports and process IDs were sanitized. We excluded weights, raw service logs, original JUnit files, full-vocabulary binaries and credentials. See `source.sha256` for the original package hash and `SHA256SUMS` for sanitized files.
