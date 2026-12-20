"""P31: verify contiguous predicted spans per request, compact holes only."""
import torch

def mark(modules, batch):
    n = batch.num_reqs
    active = batch.is_prefilling_np[:n]
    count = int(active.sum())
    for _, e in modules:
        s = getattr(e, '_s31', None)
        if s is None:
            continue
        seq = s.current()
        if getattr(s, 'segseq', None) != seq:
            s.segseq = seq
            s.mixed = s.multi = s.steps = 0
            s.next31 = {}
        s.steps += 1
        s.mixed += int(0 < count < n)
        s.multi += int(count > 1)
        if seq % 4 != 2:
            continue
        # Host scheduler arrays only. Slots are hints, never proof of identity.
        s.prev31, s.next31, s.actual31 = s.next31, {}, []
        src = dst = 0
        for i in range(n):
            size = int(batch.num_scheduled_tokens[i])
            if active[i] and size:
                slot = int(batch.idx_mapping_np[i])
                base = int(batch.num_computed_prefill_tokens_np[i])
                s.actual31.append((slot, base, size, dst))
                end = base + size
                wanted = min(size, int(batch.prefill_len_np[i]) - end)
                if wanted > 0:
                    s.next31[slot] = (end, wanted, src)
                    src += wanted
            dst += size

def match(ids, pred, s):
    holes = []
    cursor = 0
    for key, off, length, dst in getattr(s,'actual31',()):
        item = s.prev31.get(key)
        if item is None:
            continue
        base, size, src = item
        begin = max(off, base)
        k = min(off + length, base + size) - begin
        x, y = dst + begin - off, src + begin - base
        if k <= 0 or x < cursor or x+k > len(ids) or y+k > len(pred.ids):
            continue
        if not torch.equal(ids[x:x+k], pred.ids[y:y+k]):
            s.reject += 1
            continue
        if x > cursor:
            holes.append((cursor, x))
        for name, (_, host) in s.e._planes.items():
            host[x:x+k].view(torch.uint8).copy_(pred.packed[name][y:y+k])
        s.extra += k
        s.segments += 1
        s.hits += ids[x:x+k].numel()
        cursor = x+k
    if cursor < len(ids):
        holes.append((cursor, len(ids)))
    return holes

def gather(e, ids, s):
    pred = e._take_next_read() if e._overlap else None
    n = len(ids)
    if not e._fds:
        for _, host in e._planes.values():
            host[:n].view(torch.uint8).zero_()
        return
    holes = [(0, n)]
    predicted = None
    if pred is not None:
        rem = e._copy_predicted_rows(ids, pred)
        if rem == slice(None):
            holes = match(ids, pred, s)
        else:
            a,b,_ = rem.indices(n)
            holes = [(a,b)] if b > a else []
        if not holes:
            return
        predicted = pred.distinct
    # Single distinct lookup across all unmatched regions.
    original = [ids[a:b] for a,b in holes]
    work = original[0] if len(original)==1 else torch.cat(original)
    keys, inverse, shard, local = e._distinct_ids(work.flatten())
    hit = None
    if predicted is not None and predicted.numel():
        pos = torch.searchsorted(predicted, keys).clamp_(max=predicted.numel()-1)
        hit = predicted[pos] == keys
        miss = (~hit).nonzero().flatten()
    for name, (_,host) in e._planes.items():
        rows = e._distinct_rows[name][:keys.numel()]
        if hit is None:
            e._read_rows(name,shard,local,rows)
        else:
            rows[hit] = e._next_rows[name][pos[hit]]
            if miss.numel():
                lost = rows.new_empty(miss.numel(),rows.shape[1])
                e._read_rows(name,shard[miss],local[miss],lost)
                rows[miss] = lost
        start = 0
        for a,b in holes:
            out = host[a:b].flatten(0,1).view(torch.uint8)
            torch.index_select(rows,0,inverse[start:start+len(out)],out=out)
            start += len(out)
        assert start == inverse.numel()
