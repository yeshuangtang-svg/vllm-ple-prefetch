# SPDX-License-Identifier: Apache-2.0
"""Opt-in direct reads. CDLL releases the GIL while Linux AIO is in flight."""

import ctypes as ct
import errno
import os
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _reader():
    lib = ct.CDLL(str(Path(__file__).with_name("_flashple_aio.so")))
    op = lib.flashple_read
    op.argtypes = [ct.c_void_p] * 4 + [ct.c_size_t] * 3 + [ct.c_void_p]
    op.restype = ct.c_int
    return op


def direct_read(fds, bases, shard, local, rows):
    if (
        rows.device.type != "cpu"
        or rows.dtype != torch.uint8
        or rows.ndim != 2
        or not rows.is_contiguous()
    ):
        raise ValueError("Expected contiguous CPU byte rows")
    if not all(
        t.device.type == "cpu" and t.ndim == 1 for t in (fds, bases, shard, local)
    ):
        raise ValueError("Expected CPU vectors")
    if not (len(fds) == len(bases) and len(shard) == len(local) == len(rows)):
        raise ValueError("Invalid direct read dimensions")
    vec = [x.long().contiguous() for x in (fds, bases, shard, local)]
    err = _reader()(
        *(x.data_ptr() for x in vec), len(rows), rows.shape[1], len(fds), rows.data_ptr()
    )
    if err == errno.ENODATA:
        # Slow error-only branch, to match the native truncation diagnostics.
        for s, i in zip(shard.tolist(), local.tolist()):
            off = int(bases[s]) + i * rows.shape[1]
            if off + rows.shape[1] > os.fstat(int(fds[s])).st_size:
                raise ValueError(f"PLE shard file truncated at offset {off}")
    if err:
        raise OSError(err, f"PLE direct read failed: {os.strerror(err)}")
