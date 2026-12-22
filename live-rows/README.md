# Skip padded PLE rows during CUDA Graph replay

[Overview](../README.md) · [Four-way measurements](results/pairs.csv) · [All comparisons](results/summary.csv) · [Offline verification](verify.py)

A prompt with **4,097 live tokens** can run in an **8,192-position CUDA Graph**. The unused positions can still contain valid-looking row IDs from a previous step. Deduplicating the entire buffer may read rows that no live token uses.

This follow-up to P28 **limits the current step's SSD gather and host-to-device weight copy to the live prefix**. The GPU clears the unused tail in place so graph replay sees the same addresses and shapes. The change saved **16.87%** over P28 at 4,097 tokens and **−0.18%** at 4,096. Both measurements use the same graph buckets.

## Credit and scope

[Trosfy's vLLM #54129](https://github.com/vllm-project/vllm/pull/54129) already limited gathering and H2D transfers to live positions and zeroed the device tail in a separate mmap implementation. That proposal also sliced the input before hashing. It closed without merging. See also [#58815](https://github.com/vllm-project/vllm/pull/58815).

Our contribution here is the adaptation to the existing NVIDIA `disk_offload` path and its evaluation with and without P28. [PR #75914](https://github.com/vllm-project/vllm/pull/75914) moves **next-chunk** packing to the background. This experiment changes **current-chunk** staging. We have kept it separate from that PR.

```text
                       4,097 scheduled positions       4,095 padded positions
Graph input            [ live token IDs              | unused tail          ]
P28 alone              [ gather and copy weights for all 8,192 positions    ]
P28 + live rows        [ gather and copy 4,097       | zero on device       ]
Graph replay           [ same full-width device buffer and address          ]
```

For batches containing prefill and no draft tokens, the runner passes `InputBatch.num_tokens` from existing CPU metadata. Each disk-backed plane uses that count for gathering and copying. N-gram hashing, ID transfer, synchronization, scheduling, next-chunk prediction and row-ID checks stay unchanged. Host-resident tables, pure decode and steps containing draft tokens keep their previous behavior. No new I/O backend or user flag is required.

## What the four runs measure

| Arm | Upstream base | Disk path | Current-step staging |
|---|---|---|---|
| A | `64049469` | Stock buffered reads | Full graph width |
| B | A + [live rows](live-rows.patch) | Stock buffered reads | Live prefix only |
| C | A + [P28](../p28-main.patch) adapted to the common base | Linux AIO direct reads, packed prefetch | Full graph width |
| D | C + [live rows for P28](on-p28.patch) | Linux AIO direct reads, packed prefetch | Live prefix only |

C and D use the same P28 implementation. The A/B and C/D comparisons isolate live-row staging on their respective readers. A/D measures the combined path. This run used a different base and workload mix from the [original P28 benchmark](../acceptance/README.md).

| Comparison | Median paired TTFT saved | Faster groups | All four arms clean | Faster clean groups |
|---|---:|---:|---:|---:|
| A → B, live rows on stock reads | 3.04% | 126/168 | 2.73% | 113/154 |
| A → C, P28 alone | 15.91% | 154/168 | 16.12% | 144/154 |
| **C → D, live rows on P28** | **2.26%** | **145/168** | **1.67%** | **131/154** |
| A → D, combined change | 18.67% | 168/168 | 18.53% | 154/154 |

### Where the gain comes from

Each time column gives the median of the trial TTFT medians in milliseconds. Percentages are medians of paired changes. The full [summary](results/summary.csv) includes all 14 workloads, both run orders, P95 and read volume.

| Workload | A | B | A → B saved | C | D | C → D saved | D wins vs. C |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single 2,048 | 185.3 | 183.0 | +0.32% | 149.1 | 148.6 | +0.40% | 10/12 |
| Single 4,096 | 318.9 | 316.0 | +1.00% | 257.7 | 257.3 | -0.18% | 5/12 |
| Single 4,097 | 500.6 | 391.2 | +21.75% | 400.4 | 331.1 | +16.87% | 12/12 |
| Single 8,192 | 564.8 | 574.0 | -1.00% | 467.8 | 468.4 | -0.17% | 6/12 |
| Single 8,193 | 579.7 | 583.1 | -1.14% | 489.2 | 482.1 | +1.73% | 11/12 |
| Single 16,384 | 1,103.0 | 1,104.2 | -0.58% | 792.6 | 791.8 | +0.18% | 9/12 |
| Single 32,769 | 2,062.6 | 2,055.7 | +0.07% | 1,467.8 | 1,457.1 | +0.54% | 12/12 |
| Full prompts | 477.7 | 473.6 | +0.83% | 470.1 | 469.4 | +0.20% | 8/12 |
| Edit bursts of 2 | 484.0 | 305.3 | +37.40% | 458.5 | 289.3 | +36.93% | 12/12 |
| Edit bursts of 4 | 630.3 | 607.9 | +3.41% | 632.6 | 589.7 | +6.56% | 12/12 |
| Edit bursts of 8 | 1,010.7 | 923.8 | +14.12% | 906.9 | 845.0 | +6.78% | 12/12 |
| Mixed lengths | 382.9 | 327.5 | +14.13% | 370.9 | 316.5 | +14.47% | 12/12 |
| Poisson, 8/s | 364.9 | 286.6 | +20.50% | 346.2 | 269.7 | +21.61% | 12/12 |
| Short, 24/s | 204.7 | 178.2 | +13.70% | 187.8 | 167.2 | +10.75% | 12/12 |

We sent an untimed 8,192-token request before the 2,048, 4,096 and 4,097 cases to exercise a stale tail. At 4,097, median process reads fell from 256.8 to 139.5 MiB on A → B and from 513.8 to 279.0 MiB on C → D. Both ranks staged 4,097 instead of 8,192 positions. These counters measure process I/O. Physical SSD traffic and isolated H2D latency were not measured. The gain depends on the graph bucket, prior buffer contents and workload.

## Method and limitations

- Qwen4-35B-A3B BF16, two 80 GB A800 GPUs, TP=2, BF16 KV and indexer, local SSD, native QSA, asynchronous scheduling, prefix caching off. Streaming loopback HTTP used explicit token IDs. The token budget was 8192, maximum sequences 16, maximum context 131104 and prefill threshold 0. Piecewise graph buckets were 128, 512, 1024, 2048, 4096 and 8192. The GDN prefill backend was Triton.
- Two service rotations used A → B → D → C and C → D → B → A. Each service ran two warmups and six timed trials per workload per rotation. This gives 12 matched schedules per case, 168 four-way groups and 21,120 requests. We matched inputs and arrival plans by hash before export. The public CSV omits timestamps and input hashes.
- For each schedule take the median request TTFT, then compute `100 × (1 − candidate / reference)` for each pair. Positive values favor the candidate. The overall median pools groups across the 14 workloads. Trials share service processes. Treat the archived 5,000-resample intervals as descriptive.
- Eviction targeted private shard copies. SSD firmware caches were uncontrolled. The `four_clean` subset excludes groups with any flagged disk activity, client lag or resident pages. The `pair_clean` subset checks just the two arms being compared.
- Single prompts generated one token. Edit bursts used groups of 2, 4 or 8 and replaced 128 tokens in each of 48 requests. The Poisson case sent 80 requests at a mean rate of 8/s. The mixed case combined 12 longer requests with 60 shorter ones. The short case sent 128 requests at 24/s. The full case used nine full prompts. The original corpus and host-specific queue scripts are excluded.

## Correctness

[Controlled checks](results/check_all.csv) used 24 prompts per arm with eight output positions and fixed QSA ordering. Full logits, tokens and host row checks matched the reference. The [rank probes](results/probes.csv) record graph width (`n`), live positions (`real`) and positions copied (`sent`). Probes ran separately from timings.

In the [native repeats](results/native_repeat.csv), first tokens matched in all 128 observations. At 4,097 tokens, main itself produced three distinct eight-token sequences. Controlled agreement does not establish bitwise equivalence under native QSA. The targeted GPU graph tests passed 7, 10, 10 and 13 cases on A, B, C and D respectively. These are local results, with no claim of a full upstream CI run.

## Verify or try the patches

From the repository root, run `python -B live-rows/verify.py` with the standard library. It checks [coverage](results/coverage.csv), recomputes the medians and win counts for every comparison, and checks the controlled observations. It does not rerun inference or regenerate bootstrap intervals.

For the original CPU tests use a clean, built vLLM checkout with its test dependencies. Set `BUNDLE` to the absolute path of this directory first. Choose **one** patch for the source tree you have. Use separate checkouts.

**Standalone patch** on upstream [`64049469`](https://github.com/vllm-project/vllm/commit/640494691105186c785f5d8839e9903379a0d2d1)

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=""
git apply --check "$BUNDLE/live-rows.patch"
git apply "$BUNDLE/live-rows.patch"
python -m pytest -q -s "$BUNDLE/probe.py"
python -m pytest -q tests/models/qwen4_exp/test_ple.py \
  -k 'disk_ple_stages_only_valid_rows or disk_offload or host_memory_ple_stages_owned_rows'
```

The [toy probe](probe.py) exercises three live positions in eight slots with two heads. Before the patch, it fails because `os.preadv` runs 11 times for six distinct live IDs. After the patch there are six calls and the weight copy shrinks from `8 × 2 × 32` to `3 × 2 × 32`.

**P28 integration patch** on the [P28 checkout at `d2bdd1e`](https://github.com/yeshuangtang-svg/vllm/commit/d2bdd1e08c138ca69938d6040d21c26886e85ea8)

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=""
git apply --check "$BUNDLE/on-p28.patch"
git apply "$BUNDLE/on-p28.patch"
python -m pytest -q "$BUNDLE/test_combined.py" tests/models/qwen4_exp/test_ple.py \
  -k 'p28_padded_prefill or disk_prefetch or disk_ple_stages_only_valid_rows or disk_offload or host_memory_ple_stages_owned_rows'
```

The [six combination cases](test_combined.py) cover full hits, prefix hits and misses in `async` and `packed` modes. They wait for prefetch completion to test row contents and tail clearing. They cannot measure actual overlap. Local tests used Python 3.14.10, PyTorch 2.14.0+cu126 and existing native extensions.

The P28 checkout above is convenient for testing the combination. For the four-way experiment, the original harness instead applied the `vllm/*` and `tests/*` changes from the [archived P28 patch](../p28-main.patch) to `64049469` with matching prebuilt extensions, then applied `on-p28.patch` for D.
