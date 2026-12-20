from pathlib import Path as P
import difflib,ast
p='vllm/models/qwen4_exp/nvidia/ngram_embedding.py'
t='tests/models/qwen4_exp/test_ple.py'
def modify(source):
    source=source.replace('from concurrent.futures import Future, ThreadPoolExecutor','from concurrent.futures import Future, ThreadPoolExecutor\nfrom typing import NamedTuple')
    i=source.index('class Qwen4ExpPLEDiskOffloadEmbedding(')
    source=source[:i]+'''class _PrefetchedRows(NamedTuple):
    # Request order for direct copies, sorted ids for the general fallback.
    ids: torch.Tensor
    distinct: torch.Tensor
    packed: dict[str, torch.Tensor]


'''+source[i:]
    source=source.replace('self._next_read: tuple[Future, torch.Tensor] | None','self._next_read: Future[_PrefetchedRows] | None')
    i=source.index('    def _gather_host_rows(')
    j=source.index('        ids, inverse, shard, local = self._distinct_ids(ids.flatten())',i)
    source=source[:i]+'''    def _copy_predicted_rows(
        self, ids: torch.Tensor, prediction: _PrefetchedRows
    ) -> slice:
        """Copy a matching span, returning the range still to gather.

        Mixed prefill/decode steps can add tokens before or after the
        predicted chunk. Compare actual row ids, never request positions.
        """
        expected = prediction.ids
        count = min(len(ids), len(expected))
        if not count:
            return slice(None)
        if torch.equal(ids[:count], expected[:count]):
            match = slice(count)
            remaining = slice(count, None)
        elif len(ids) != len(expected) and torch.equal(ids[-count:], expected[-count:]):
            match = slice(-count, None)
            remaining = slice(-count)
        else:
            return slice(None)

        for name, (_, host) in self._planes.items():
            target = host[: len(ids)][match].view(torch.uint8)
            target.copy_(prediction.packed[name][match])
        return remaining

    def _gather_host_rows(self, ids: torch.Tensor) -> None:
        prediction = self._take_next_read() if self._overlap else None
        num_tokens = ids.shape[0]
        if not self._fds:
            for _, host in self._planes.values():
                host[:num_tokens].view(torch.uint8).zero_()
            return

        remaining = slice(None)
        predicted = None
        if prediction is not None:
            remaining = self._copy_predicted_rows(ids, prediction)
            ids = ids[remaining]
            if not ids.numel():
                return
            predicted = prediction.distinct

'''+source[j:]
    source=source.replace('out = host[:num_tokens].flatten(0, 1).view(torch.uint8)','out = host[:num_tokens][remaining].flatten(0, 1).view(torch.uint8)')
    i=source.index('        ids, _, shard, local = self._distinct_ids(self._next_ids')
    j=source.index('        except Exception as e:',i)
    return source[:i]+'''        # The runner may overwrite the transfer buffer before the worker runs.
        expected = self._next_ids[:num_tokens].clone()

        @torch.inference_mode()
        def read() -> _PrefetchedRows:
            ids, inverse, shard, local = self._distinct_ids(expected.flatten())
            packed = {}
            for name, rows in self._next_rows.items():
                distinct = rows[: ids.numel()]
                self._read_rows(name, shard, local, distinct)
                # Keep the sorted rows intact for arbitrary scheduler changes.
                packed[name] = torch.index_select(distinct, 0, inverse).view(
                    num_tokens, -1, distinct.shape[1]
                )
            return _PrefetchedRows(expected, ids, packed)

        self._next_read = _overlap_executor().submit(read)

    def _take_next_read(self) -> _PrefetchedRows | None:
        pending, self._next_read = self._next_read, None
        if pending is None:
            return None
        try:
            return pending.result()
'''+source[j:].replace('        return ids\n\n    def _read_rows(', '\n    def _read_rows(', 1)
def tests(src):
    i=src.index('def test_ple_model_state_predicts_next_prefill_chunk')
    return src[:i]+'''@pytest.mark.parametrize(
    ("predicted", "actual"),
    [
        ([1, 2, 1], [1, 2, 1]),  # Exact, including a duplicate.
        ([1, 2], [1, 2, 3]),  # Extra decode token at the end.
        ([1, 2], [3, 1, 2]),  # Extra decode token at the front.
        ([1, 2, 3], [1, 2]),  # Shortened prefix.
        ([1, 2, 3], [2, 3]),  # Shortened suffix.
        ([1, 2], [2, 1]),  # Reordered requests.
        ([1, 2], [3, 4]),  # New requests after cancellation.
    ],
)
def test_disk_offload_predicted_spans(
    monkeypatch, predicted: list[int], actual: list[int]
) -> None:
    """Use CPU byte planes to cover the weight and scale scatter paths."""
    embedding = object.__new__(Qwen4ExpPLEDiskOffloadEmbedding)
    embedding._overlap = True
    embedding._fds = {"test": 1}
    embedding._next_read = None
    embedding.org_vocab_size = 16
    embedding._shard_size = 16
    embedding._next_ids = torch.zeros((4, 2), dtype=torch.int64)
    embedding._planes = {}
    embedding._next_rows = {}
    embedding._distinct_rows = {}
    tables = {}
    for name, width in (("weight", 8), ("weight_scale", 2)):
        tables[name] = torch.arange(16 * width, dtype=torch.uint8).view(16, width)
        host = torch.full((4, 2, width), 255, dtype=torch.uint8)
        embedding._planes[name] = (None, host)
        embedding._next_rows[name] = torch.empty((8, width), dtype=torch.uint8)
        embedding._distinct_rows[name] = torch.empty((8, width), dtype=torch.uint8)

    reads = []

    def read(name, shard, local, rows):
        if name == "weight":
            reads.extend(local.tolist())
        rows.copy_(tables[name][local])

    monkeypatch.setattr(embedding, "_read_rows", read)

    def tokens(values):
        return torch.tensor([[i, i + 5] for i in values])

    expected = tokens(predicted)
    ids = tokens(actual)
    embedding._next_ids[: len(predicted)].copy_(expected)
    embedding.start_next_read(len(predicted))
    embedding._next_ids.zero_()
    if predicted == actual:
        # The worker already built the final ordering. No second sort.
        embedding._next_read.result()
        monkeypatch.setattr(embedding, "_distinct_ids", lambda _: pytest.fail("resort"))
    embedding._gather_host_rows(ids)
    for name, (_, host) in embedding._planes.items():
        assert torch.equal(host[: len(actual)], tables[name][ids])
        assert (host[len(actual) :] == 255).all()
    # Do not issue a second disk read for a row already fetched.
    all_ids = expected.flatten().tolist() + ids.flatten().tolist()
    assert sorted(reads) == sorted(set(all_ids))
    assert embedding._next_read is None


'''+src[i:]
def main():
 a=[]
 for name,fn in [(p,modify),(t,tests)]:
    before=(P('base')/name).read_text(encoding='utf8')
    text=fn(before)
    ast.parse(text)
    f=P('patched')/name;f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(text.encode())
    a.extend(difflib.unified_diff(before.splitlines(True),text.splitlines(True),fromfile='a/'+name,tofile='b/'+name))
 P('p28.patch').write_bytes(''.join(a).encode())
if __name__=='__main__':main()
