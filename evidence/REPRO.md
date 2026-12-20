# Reproducing the Qwen4Exp disk PLE measurements

## Inspect without hardware

Run `python verify.py` in this directory. It checks prompt hashes, sample counts, nonoverlapping HTTP windows, paired TTFT summaries, diagnostic counts, quality and the SHA-256 manifest. No requests leave the machine. Open `requests.csv` for individual measured responses, `pairs.csv` for matched differences and `summary.csv` for per-length medians, ranges and wins. The same request contributes to multiple comparisons. Never add the pair counts together. Files in `runs/` include warmups (negative rep). `service/` stores expanded command vectors, selected log lines and counters. `tests/` contains pytest outcomes, durations, static checks and a build excerpt.

Source pins and per-file checks are in `environment.json`, `sourcetrees.json` and `sourcetrees2.json`. The first two patch identifiers are Git trees, not signed commits. Transfer the two patches from the review bundle if rebuilding. Do not add the benchmark harness to the upstream source diff.

## Sources and builds

Use four separate, locally provisioned vLLM source worktrees. MAIN_SRC, FIRST_SRC and BOTH_SRC start at `28813522cd95f1b49abcffa2d9a47616b507893e`. PR_SRC is the complete #66941 tree at `781b1a7880c5ff62db0ff0cc49a4b27a161acb55`. The commands below assume absolute paths. Provision each tree's build/runtime dependencies and its third-party sources first. The test machine used Python 3.14.10, GCC 13 for native extensions, Torch 2.14.0+cu126, CUDA toolkit 12.8, Triton 3.8.0, Linux, and an Intel NVMe device. The harness also needs psutil. Do not load Python extensions from older interpreters.

```bash
export MAIN_SRC=/path/to/main FIRST_SRC=/path/to/first
export BOTH_SRC=/path/to/both PR_SRC=/path/to/66941
export PATCHES=/path/to/draft
export PLE_SOURCE=/path/to/Qwen4-35B-A3B
export CUDA_DEVICE_ORDER=PCI_BUS_ID TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=24 NVCC_THREADS=2 VLLM_TARGET_DEVICE=cuda
git -C "$FIRST_SRC" apply "$PATCHES/01-prefetch.patch"
git -C "$BOTH_SRC" apply "$PATCHES/01-prefetch.patch"
git -C "$BOTH_SRC" apply "$PATCHES/02-direct.patch"
for dir in "$MAIN_SRC" "$FIRST_SRC" "$BOTH_SRC" "$PR_SRC"; do
  (cd "$dir" && python setup.py build_ext --inplace)
done
PYTHONPATH="$BOTH_SRC" python -c 'from vllm.fs_io_C import read_ple_rows'
```

For reproducibility, rebuilding each tree above is preferable. Timed services used the same existing SM80 compute binaries (afee139e) and separately built filesystem extensions. The independent full build checks the combined patch separately. Early series `wave*_main` used the stock main Python path with an unused additional binding in the filesystem extension. These measurements are retained for audit only. The reported main comparison uses `buf*_bare`, with stock main filesystem source, an unmodified extension and no direct-read binding. `buf*_basync` and `buf*_buffered` use **only patch 01** and the same stock extension. `wave*_packed` uses both patches. #66941 uses its own io_uring reader, 16 threads, queue depth 16 and overlap. The two complete implementations differ in revision and reader. No comparison across them isolates packing.

## Real serving

Use a fresh copy of `repro/` on local NVMe. Provide the BF16 checkpoint with 11 files containing the PLE shards. The model and corpora are not redistributed. The private working copy needs over 160 GiB free. Only the PLE-bearing files are copied and SHA-256 checked, the rest are symlinked. Never run the cache controls on shared checkpoint files. No global cache flush. Reserve idle GPUs before running, use six for rotation or two for the sequential alternative. The scripts do not reserve devices.

```bash
cd repro
bash run.sh prepare
bash run.sh rotate
bash run.sh buffered
CUDA_VISIBLE_DEVICES=2,3 bash run.sh direct
```

With two devices and no parallel servers, after `prepare` run the following instead. Use new labels in each block.

```bash
export CUDA_VISIBLE_DEVICES=0,1
bash run.sh one buf1_bare plain bare 1
bash run.sh one buf1_basync first basync 1
bash run.sh one buf1_buffered first buffered 1
bash run.sh one wave1_pr pr pr 1
bash run.sh one wave1_packed p28 packed 1
bash run.sh direct
```

The harness starts real loopback vLLM OpenAI servers. TP2, BF16 weights/KV, 8192-token budget, long threshold 0, 16 sequences, 131104 maximum length, chunked prefill, no prefix cache or async scheduling, Triton GDN, native QSA, PIECEWISE breakable graphs and compilation mode NONE. Streaming requests send explicit token IDs, ignore EOS, disable extra special tokens and request eight greedy tokens. TTFT begins immediately before opening the HTTP request and ends on receipt of the first SSE event containing a token ID. Only one measured request is in flight. The timer excludes cold-page setup. See the JSON command arrays for every server argument. Full requests finish before the next request starts.

- Each rotation uses three fixed TP pairs (0/1, 2/3, 4/5). Each arm moves to each pair once. Two warmups and four measurements per prompt, per pair. A lock serializes request I/O across our three services. Filesystem experiments share a server with other jobs. A separate CUDA build ran during part of the campaign. No exclusive-host claim.
- Cold denotes private file pages after per-file DONTNEED, checked with mincore. Warm denotes immediate replay of the same prompt. Direct arms bypass the file cache. These labels do not describe the SSD controller cache. Process read bytes are not physical NAND bytes.
- The direct async/packed control is a separate two-block AB/BA run (two warmups and five measured repeats per block, same device pair). It changes only the packing mode, on production code identical to the current patch. Only test code was subsequently extended.
- Match by token hash, physical pair and repetition. Service blocks run at different times. Report median TTFT in ms and median of 100 × (1 − candidate / reference) per matched pair. Show min/max rather than inferring population uncertainty from repeated timings of one synthetic prompt. The 8K case has no lookahead. It is a negative control.
- `python verify.py` verifies the supplied complete snapshot. To analyze a fresh full rotation, collect the resulting `wave*.jsonl`, `buf*.jsonl`, `async-*.jsonl`, `packed-*.jsonl` under a new `runs/` directory with sibling `inputs.json`, then call `python -c 'import pathlib,verify; verify.analyze(pathlib.Path("/absolute/new-results"),write=True)'` from the evidence root. The reduced two-device example has fewer repetitions and cannot be scored as the full rotation.

## Diagnostics only

Use separate fresh directories, never the timed process. In a clean copy of repro, run these with the same source and checkpoint variables. The instrumentation modifies only copies. Diagnostic model inputs are synthetic except for the teacher-forcing set.

```bash
export CUDA_VISIBLE_DEVICES=0,1
bash diagnose.sh prepare
bash diagnose.sh numeric
bash diagnose.sh profile
# Optional when the 18 input documents are locally available
export PLE_CORPUS=/path/to/corpus.json
bash diagnose.sh quality
```

The corpus is a JSON array of 18 objects with `id` and `ids`. The packet publishes document IDs, SHA-256 of JSON token arrays, negative log likelihood sums, per-document loss digests and generated IDs. It withholds document text, source tokens and model weights. Reproducing exact PPL requires the matching local corpus. The prompt-logprob run uses a budget of 2048, not the serving budget. Perplexity is exp(total NLL / 76782). Compare within an identical configuration only.

`stable` uses stable argsort in a diagnostic copy of the QSA selector beyond 512 blocks. The PR does not modify QSA. `native` keeps the stock selector. Forced controls record raw logits before enforcing equal continuation histories. Compare row bytes only when actual IDs also match. A forced token match is not a greedy correctness result. A missing final rank-1 async hash in a forced 128K native run was recovered from its saved raw BF16 values expanded to FP32. See auditreport2.py for the consistency check. Raw dense logits remain on the test host. Output hashes and synthetic token records are included. Instrumented profiles toggle packing in one engine with five repetitions per prompt. profile.csv sums per-rank times over each request and excludes the first chunk. Match/gather excludes waiting for the Future. Worker time overlaps GPU execution. Do not add worker and foreground times or interpret them as HTTP latency.

## Tests

Run each command at the corresponding source root with its own in-place build. See tests/pytest.json for actual per-suite summaries. Full PLE files run without a forced sync checker. Targeted graph tests use strict sync checks.

```bash
export CUDA_VISIBLE_DEVICES=4,5 OMP_NUM_THREADS=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1
export PYTHONPATH="$PWD"
python -m pytest --timeout=240 --tb=short -q tests/models/qwen4_exp/test_ple.py
# Combined build
python -m pytest --timeout=240 --tb=short -q tests/v1/kv_offload/tiering/test_fs_tier.py
VLLM_GPU_SYNC_CHECK=error python -m pytest --timeout=210 --tb=short -q tests/models/qwen4_exp/test_ple.py -k 'host_staged_ple_matches_resident_table_under_graph_replay or disk_offload or disk_prefetch or disk_direct'
```

## Additional checks and data notes

- `sourcetrees2.json` compares the reference, two patch trees, clean build and the full external comparison against tracked source blobs. It covers Python and C/CUDA sources under vllm and csrc, the top-level CMake file and the PLE test. It does not identify every third-party dependency. The earlier `sourcetrees.json` retains two mismatches for the audit-only main build and its initial Python overlay. The main comparator in the results table uses the clean source pair. Earlier numerical diagnostics used stock main Python, with the unused binding present.
- Run `PYTHONPATH="$FIRST_SRC" python oracle11.py` or use BOTH_SRC from repro/. The 4,096-case synthetic two-plane oracle compares repeated, reordered, prefix/suffix, partial and abandoned predictions to direct tensor indexing. It is not a disk benchmark.
- Repeat the strict test selection above without `or disk_direct` for the Python-only patch. The SM80-only run appends `-k "not test_ple_pool_checkpoint_shards_and_cuda_graph"` to the unfiltered test command. Full test reports record both RDMA errors and the skipped NVLink case. These tests need a different GPU environment. They were not patched to pass.
- The native primary repeat and forced-token controls run on main itself, including the same diagnostic hooks. See `rawcheck.json`. Across all four teacher-forced runs the saved raw logits match by ordered SHA-256 on both ranks. An asynchronous label change assigned one rank-1 JSON record from doc09 to doc10 in real_buf. The two raw files were correct. `repro/rawcheck.py` reconstructs all 120 digests per run from unmodified FP32 containers holding the BF16 values. It requires the raw tensors generated by a fresh diagnostic run. The filename-based count in qreport2.py is retained as a separate diagnostic and can overcount when a label changes. In stable-summary.csv, the device column is unmeasured and zero for comparisons without base GPU instrumentation. Native forced comparisons and the teacher-forced device hashes have both sides.
- Worker shutdown issued resource-tracker warnings. See tests/cleanup.json for the post-exit presence check of named resources. The #66941 revision reported graph capture and io_uring in startup logs but did not emit the same per-mode graph counters. No unsupported counter is imputed. The PR build and baseline did emit per-mode step counters. The initial #66941 process could not load an older Python extension. The timed service used an isolated Python 3.14 orjson build. All trial records come from successful starts.

