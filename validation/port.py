"""Minimal full-match packing experiment on vLLM #66941 (781b1a78)."""
import pathlib,sys
p=pathlib.Path(sys.argv[1])/'vllm/models/qwen4_exp/nvidia/ngram_embedding.py'
s=p.read_text()
def change(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
change('        num_tokens = ids.shape[0]\n        if not self._fds:', '''        num_tokens = ids.shape[0]
        if predicted is not None and torch.equal(ids, self._packed_ids):
            for name, (_, host) in self._planes.items():
                host[:num_tokens].flatten(0, 1).view(torch.uint8).copy_(self._packed_rows[name])
            return
        if not self._fds:''')
change('        ids, _, shard, local = self._distinct_ids(self._next_ids[:num_tokens].flatten())','''        self._packed_ids = self._next_ids[:num_tokens].clone()
        ids, inverse, shard, local = self._distinct_ids(self._packed_ids.flatten())''')
change('        self._next_read = (_overlap_executor().submit(read), ids)', '''            self._packed_rows = {
                name: rows.index_select(0, inverse)
                for name, rows in self._next_rows.items()
            }

        self._next_read = (_overlap_executor().submit(read), ids)''')
compile(s,str(p),'exec')
p.write_text(s)
