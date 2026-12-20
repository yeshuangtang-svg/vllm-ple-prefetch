# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-project/vllm PR 66941, see sources.json.
# Single aligned BF16 table, CPU IDs, no fallback or framework dependencies.
from concurrent.futures import ThreadPoolExecutor
import logging,mmap,torch,os
import eng_spans as fs_io_C
logger=logging.getLogger(__name__)
# One thread reads every module's predicted rows, in submission order.
_overlap_pool: ThreadPoolExecutor | None = None


def _overlap_executor() -> ThreadPoolExecutor:
    global _overlap_pool
    if _overlap_pool is None:
        _overlap_pool = ThreadPoolExecutor(1, thread_name_prefix="ple-overlap")
    return _overlap_pool



class Stage:
    def __init__(self,path,rows,capacity,threads,backend="io_uring"):
        self.backend=fs_io_C.read_spans_init(threads,16,backend=="io_uring")
        if self.backend!=backend: raise RuntimeError(self.backend)
        self._overlap=False
        self._next_read=None
        self._next_ids=torch.empty((capacity,16),dtype=torch.long)
        self._shard_size=self.org_vocab_size=rows
        self._fds={'table': os.open(path,os.O_RDONLY|os.O_DIRECT)}
        fd=torch.tensor([self._fds['table']],dtype=torch.int64)
        self._sources={'weight':(fd,torch.tensor([4096],dtype=torch.long))}
        self._direct_fds={'weight':fd}
        self.host=torch.empty((capacity,16,128),dtype=torch.int16)
        self._planes={'weight':(None,self.host)}
        self._distinct_rows={'weight':torch.empty((capacity*16,256),dtype=torch.uint8)}
        self._next_rows={'weight':torch.empty_like(self._distinct_rows['weight'])}
    def close(self):
        self._take_next_read()
        os.close(self._fds.pop('table'))

    def _distinct_ids(
        self, ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sorted distinct ids, the inverse map, and each id's shard and row."""
        ids, inverse = ids.unique(return_inverse=True)
        if ids.numel() and not 0 <= ids[0] <= ids[-1] < self.org_vocab_size:
            raise IndexError(f"PLE id out of range for {self.org_vocab_size} rows")
        shard = ids // self._shard_size
        return ids, inverse, shard, ids - shard * self._shard_size

    def _gather_host_rows(self, ids: torch.Tensor) -> None:
        predicted = self._take_next_read() if self._overlap else None
        num_tokens = ids.shape[0]
        if not self._fds:
            for _, host in self._planes.values():
                host[:num_tokens].view(torch.uint8).zero_()
            return
        ids, inverse, shard, local = self._distinct_ids(ids.flatten())
        hit = None
        if predicted is not None and predicted.numel():
            pos = torch.searchsorted(predicted, ids).clamp_(max=predicted.numel() - 1)
            hit = predicted[pos] == ids
            miss = (~hit).nonzero().flatten()
        for name, (_, host) in self._planes.items():
            rows = self._distinct_rows[name][: ids.numel()]
            if hit is None:
                self._read_rows(name, shard, local, rows)
            else:
                rows[hit] = self._next_rows[name][pos[hit]]
                if miss.numel():
                    missed = rows.new_empty(miss.numel(), rows.shape[1])
                    self._read_rows(name, shard[miss], local[miss], missed)
                    rows[miss] = missed
            out = host[:num_tokens].flatten(0, 1).view(torch.uint8)
            torch.index_select(rows, 0, inverse, out=out)

    def start_next_read(self, num_tokens: int) -> None:
        """Read the rows of `_next_ids[:num_tokens]` on the overlap thread.

        Called after `stage_rows`, so the GPU runs this step while the rows of
        the predicted next chunk are read.
        """
        self._take_next_read()
        if not self._fds or not num_tokens:
            return
        ids, _, shard, local = self._distinct_ids(self._next_ids[:num_tokens].flatten())

        def read() -> None:
            for name, rows in self._next_rows.items():
                self._read_rows(name, shard, local, rows[: ids.numel()])

        self._next_read = (_overlap_executor().submit(read), ids)

    def _take_next_read(self) -> torch.Tensor | None:
        """Wait for the pending overlap read and return the ids it read."""
        pending, self._next_read = self._next_read, None
        if pending is None:
            return None
        future, ids = pending
        try:
            future.result()
        except Exception as e:
            # The step reads the rows itself and reports any real error.
            logger.warning("PLE overlap read failed, reading the rows now: %s", e)
            return None
        return ids


    def _read_rows(self,name,shard,local,rows):
        fds, bases = self._sources[name]
        page, row_bytes = mmap.PAGESIZE, rows.shape[1]
        start = bases[shard] + local * row_bytes
        if name in self._direct_fds:


            # One batched O_DIRECT read of every row, GIL released.
            direct = self._direct_fds[name][shard]
            try:
                fs_io_C.batch_read_spans(
                    direct.numpy(), start.numpy(), row_bytes, rows.numpy()
                )
            except OSError:
                # Name a row past the end of its file, as the buffered path does.
                size = {fd: os.fstat(fd).st_size for fd in set(direct.tolist())}
                for fd, offset in zip(direct.tolist(), start.tolist()):
                    if offset + row_bytes > size[fd]:
                        raise ValueError(
                            f"PLE shard file {os.readlink(f'/proc/self/fd/{fd}')} "
                            f"is truncated at offset {offset}"
                        ) from None
                raise
            return

        raise RuntimeError('direct reads required')
