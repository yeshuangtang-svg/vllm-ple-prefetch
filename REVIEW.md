# Code review guide

PR title — `[Perf][Qwen4Exp] Move disk-backed PLE row gathering off the critical path`

[Results](README.md) · [PR text](PR_BODY.md) · [Measured patch](p28-main.patch) · [Validation guide](validation/README.md)

## Start with the main comparison

The [final benchmark](acceptance/README.md) compares upstream main, the full #66941 and `packed` on the same GPUs with identical scheduling settings, including asynchronous scheduling. A fourth mode, `async`, isolates packing. At 128K with cold pages, `packed` saved 21.39% against #66941 and 5.86% against `async`. The earlier 23.63% came from an experimental port to #66941. Keep these comparisons separate. Also review the 16K first-token mismatches, P95 at concurrency eight and disk reads on repeated requests.

## Design decisions for reviewers

[#66464](https://github.com/vllm-project/vllm/pull/66464) proposed batched direct reads. [#66941](https://github.com/vllm-project/vllm/pull/66941) moves reads for the next chunk to the background. This patch also restores token order in a CPU worker. The inference thread checks the actual row IDs before reuse.

- **Measured implementation.** [p28-main.patch](p28-main.patch) was developed independently on vLLM main `0de17f47`. Both `async` (prefetch only) and `packed` (prefetch plus background packing) use the patch's Linux AIO reader.
- **Experiment only.** [port.py](validation/port.py) adds full-hit packing to #66941 at `781b1a78` with its existing io_uring reader. This script is outside the upstream patch.
- **Historical end-to-end results.** The [earlier patch](evidence/previous-p28.patch) ran against main `28813522` and the original #66941 under synchronous scheduling. Use the current `async` and `packed` comparison to estimate the incremental gain.

Linux AIO and io_uring both provide asynchronous disk I/O. Reusing the upstream reader interface could reduce the cost of maintaining a second direct reader.

| File | Responsibilities and review points |
|---|---|
| `vllm/config/engram.py` | Two independent options, both off by default. Both require disk offload and CUDA. |
| `vllm/models/qwen4_exp/nvidia/model_state.py` | Build predictions from CPU scheduling metadata only for the enabled model. The general scheduler stays unchanged. |
| `…/ple_prefetch.py` | Map known tokens, context and offsets. The worker owns input snapshots and table references. Check the returned row IDs, copy matches and fetch misses by ID. |
| `…/ngram_embedding.py` | Bind files, handle O_DIRECT, retry an entire plane on failure and manage host staging. Bypass the busy process-local direct reader during an in-flight mismatch. |
| `csrc/ple_aio.cpp` | Check ordering and lengths, align to 4096 bytes, coalesce pages, manage the thread pool and drain pending I/O on error. The maximum row size is 4096 bytes. |
| `CMakeLists.txt`, `csrc/fs_io.cpp` | Integrate with the existing filesystem extension and compile conditionally on Linux. |
| `tests/models/qwen4_exp/test_ple.py`, `docs/features/engram.md` | Cover mismatches, cancellation, truncation, fallback and configuration. Document CPU memory use and limitations. |

## Cancellation and recovery

The previous version could call `Future.exception()` or `result()` while a prediction was running, blocking an unrelated batch. The revised version cancels queued work and retains one reference to a stale running task until it finishes. Only then can a new prediction start. Stale reads cannot overwrite the current request's staging buffers. Matching predictions can still wait for I/O. Kernel hangs and system-wide device congestion remain outside the scope of this fix.

[Before](validation/results/before.txt) · [After](validation/results/after.txt) · [Targeted tests](validation/results/quicktest.txt) · [Filesystem regression](validation/results/fstest.txt) · [Pre-commit](validation/results/lint2.log)

Apply the old and new patches to separate copies of the same main revision. Use the candidate's test file in both trees. The older tree reused the newly compiled extension for this Python behavior comparison.

```bash
python -m pytest --timeout=60 --tb=short -q tests/models/qwen4_exp/test_ple.py -k does_not_wait_for_obsolete_io
```

## Upstream review and reproduction

[PR #75914](https://github.com/vllm-project/vllm/pull/75914) uses commit [`d2bdd1e`](https://github.com/vllm-project/vllm/commit/d2bdd1e08c138ca69938d6040d21c26886e85ea8) on `4ad0b86`. The local draft records the pre-submission discussion. See the upstream PR for the current text and checks.

The public snapshot includes [paired timings](acceptance/results/pairs.csv), [reproduction steps](acceptance/README.md) and [correctness records](validation/README.md). The performance data use the earlier `0de17f47` base. Mixed-request latency variation and output differences under native QSA remain open questions.
