"""Host-reader stress test. The GPU step is a configurable delay, not an inference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import tempfile
import time
import numpy as np
import torch
from stage_pr import Stage


def run(args):
    if (
        args.steps < 2
        or args.steps % 2
        or args.tokens < 1
        or args.reps < 2
        or args.compute_ms < 0
    ):
        raise ValueError(
            "Use a positive token count, even number of steps, >=2 reps and nonnegative compute time"
        )
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(1)
    rows = 131072
    table = rng.integers(-32768, 32768, size=(rows, 128), dtype=np.int16)
    ids = torch.from_numpy(
        rng.integers(0, rows, size=(args.steps, args.tokens, 16), dtype=np.int64)
    )
    ids[:, ::4] = ids[0, ::4].clone()
    with tempfile.TemporaryDirectory(dir=args.directory) as td, ThreadPoolExecutor(
        max_workers=1
    ) as pool:
        file = Path(td) / "mock.bin"
        with file.open("wb") as f:
            f.write(bytes(4096))
            table.tofile(f)
            f.flush()
            os.fsync(f.fileno())
        stage = Stage(file, rows, 2 * args.tokens, args.threads, args.backend)

        def read(x):
            stage._gather_host_rows(x)
            return stage.host[: len(x)].clone()

        def trial(mode, check=False):
            stage._overlap = mode == "predicted"
            window = {"window1": 1, "window2": 2}.get(mode)
            t = time.perf_counter()

            def submit(i):
                return pool.submit(read, ids[i : i + window].flatten(0, 1))

            if window:
                future = submit(0)
            for i, x in enumerate(ids):
                if not window:
                    out = read(x)
                    if stage._overlap and i + 1 < len(ids):
                        stage._next_ids[: len(x)].copy_(ids[i + 1])
                        stage.start_next_read(len(x))
                else:
                    if i % window == 0:
                        data = future.result().view(window, *x.shape, 128)
                        if i + window < len(ids):
                            future = submit(i + window)
                    out = data[i % window]
                if check:
                    if not np.array_equal(out.numpy(), table[x.numpy()]):
                        raise AssertionError((mode, i))
                if args.compute_ms:
                    time.sleep(args.compute_ms / 1000)
            return (time.perf_counter() - t) * 1000

        try:
            modes = ["sync", "predicted", "window1", "window2"]
            for mode in modes:
                trial(mode, True)
                trial(mode)
                trial(mode)
            samples = []
            for i in range(args.reps):
                ring = modes if i % 2 == 0 else modes[::-1]
                samples.append(
                    {
                        ring[(j + i // 2) % 4]: trial(ring[(j + i // 2) % 4])
                        for j in range(4)
                    }
                )
            print(
                json.dumps(
                    dict(
                        backend=stage.backend,
                        synthetic=True,
                        rows=rows,
                        settings=vars(args),
                        exact=True,
                        times_ms=samples,
                        median_ms={
                            m: statistics.median(r[m] for r in samples) for m in modes
                        },
                    )
                )
            )
        finally:
            stage.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", default=".")
    p.add_argument("--backend", choices=["io_uring", "pread"], default="pread")
    p.add_argument("--compute-ms", type=float, default=1)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    run(p.parse_args())
