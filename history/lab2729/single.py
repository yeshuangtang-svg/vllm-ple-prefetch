"""One-step PLE overlap, with no change to vLLM's prediction or row budget."""
import torch,time
class OneStep:
    def __init__(self,st,kind):
        self.st=st;self.e=st['e'];self.kind=kind;self.job=None
        self.stats=dict(issued=0,exact=0,partial=0,failed=0,hit_rows=0,predicted_rows=0,wait_ms=0.)
    def start(self,n):
        self.flush()
        e=self.e
        if not e._fds or not n:return
        # Snapshot before vLLM reuses its host ID transfer plane.
        pred=e._next_ids[:n].clone()
        def work():
            with torch.inference_mode():
                k,inv,sh,loc=e._distinct_ids(pred.flatten())
                rows=e._next_rows['weight'][:len(k)]
                e._read_rows('weight',sh,loc,rows)
                packed=None
                if self.kind!='bg':packed=torch.index_select(rows,0,inv)
                return k,packed
        self.job=(self.st['pool'].submit(work),pred)
        self.stats['issued']+=1
        self.stats['predicted_rows']+=pred.numel()
    def flush(self):
        if self.job:
            f,_=self.job;self.job=None
            try:f.result()
            except Exception:self.stats['failed']+=1
    def gather(self,x):
        if self.job is None:return self.st['orig'](x)
        f,pred=self.job;self.job=None
        e=self.e
        t=time.perf_counter()
        try:k,packed=f.result()
        except Exception:
            self.stats['failed']+=1
            return self.st['orig'](x)
        self.stats['wait_ms']+=1000*(time.perf_counter()-t)
        if packed is not None:
            dst=e._planes['weight'][1][:len(x)].view(torch.uint8).reshape(-1,256)
            if torch.equal(x,pred):
                self.stats['exact']+=1
                self.stats['hit_rows']+=x.numel()
                dst.copy_(packed)
                return
            if self.kind=='partial':
                u=min(len(x),len(pred))
                # Mixed decode/prefill can prepend or append decode IDs.
                # Copy a prefix or suffix only if all the live row IDs agree.
                if torch.equal(x[:u],pred[:u]):a=0;pos=0
                elif torch.equal(x[-u:],pred[-u:]):a=len(x)-u;pos=len(pred)-u
                else:a=None
                if a is not None and u:
                    self.stats['partial']+=1
                    width=x[0].numel()
                    self.stats['hit_rows']+=u*width
                    dst[a*width:(a+u)*width].copy_(packed[pos*width:(pos+u)*width])
                    if len(x)>u:
                        left=x[:a] if a else x[u:]
                        ids,inv,sh,loc=e._distinct_ids(left.flatten())
                        rows=e._distinct_rows['weight'][:len(ids)]
                        e._read_rows('weight',sh,loc,rows)
                        dest=dst[:a*width] if a else dst[u*width:]
                        torch.index_select(rows,0,inv,out=dest)
                    return
        # Pass a completed upstream-compatible future and its sorted ID vector.
        e._next_read=(f,k)
        return self.st['orig'](x)
