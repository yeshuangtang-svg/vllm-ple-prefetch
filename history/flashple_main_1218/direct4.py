"""Sensitivity experiment only. Use #66941's exact io_uring reader with all schedules."""
from pathlib import Path as P
import ast,shutil
D=P.cwd()
V=D/'direct'/'vllm'
B=D.parent/'upstream'/'vllm'
shutil.copytree(D/'switch'/'vllm',V,symlinks=True,ignore=shutil.ignore_patterns('fs_io_C*.so'))
shutil.copyfile(B/'fs_io_C.abi3.so',V/'fs_io_C.abi3.so')
def get(s,name):
    node,=[n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.FunctionDef) and n.name==name]
    return ''.join(s.splitlines(True)[node.lineno-1:node.end_lineno])
fn='models/qwen4_exp/nvidia/ngram_embedding.py'
d=(V/fn).read_text()
b=(B/fn).read_text()
d=d.replace(get(d,'bind_file_shards'),get(b,'bind_file_shards')+'\n'+get(b,'_open_direct'))
d=d.replace(get(d,'_read_rows'),get(b,'_read_rows'))
d=d.replace('        self.lab_mode=0','''        self._reader="io_uring"
        self._reader_threads=self._reader_queue_depth=16
        self._direct_fds={}
        self.lab_mode=0''')
d=d.replace(get(d,'_gather_host_rows'),'''    def _gather_host_rows(self,ids):
        if self.lab_mode==0:self._main(ids)
        elif self.lab_mode==1:self._pr(ids)
        else:self._candidate(ids)
        from labcontrol import page
        if page[24]:
            assert self._direct_fds
            keys,inv,sh,loc=self._distinct_ids(ids.flatten())
            actual=self._planes["weight"][1][:len(ids)].view(torch.uint8).reshape(-1,256)
            rows=actual.new_empty((len(keys),256))
            self._read_rows("weight",sh,loc,rows)
            if not torch.equal(actual,rows[inv]):raise RuntimeError("direct readback mismatch")
            import struct
            offset=128+8*torch.distributed.get_rank()
            struct.pack_into("<Q",page,offset,struct.unpack_from("<Q",page,offset)[0]+1)

''')
compile(d,fn,'exec')
(V/fn).write_text(d)
txt=P('pair4.py').read_text().replace("D/'switch'","D/'direct'").replace("p,s.url=s.server(kind,'D')","""with open(s.U/'accept_p28_1217/nvme2n1.lock','a') as lk:
    fcntl.flock(lk,fcntl.LOCK_EX)
    p,s.url=s.server(kind,'D')""")
txt=txt.replace("for state in ['cold','warm']:","for state in ['direct']:").replace("                        s.trial(j,rep,state)","""                        page[24]=int(rep==-2)
                        struct.pack_into('<QQ',page,128,0,0)
                        s.trial(j,rep,state)
                        count=struct.unpack_from('<QQ',page,128)""").replace("                        with (s.T/'proof.jsonl')","""                        if rep==-2:assert count==(checks[0][1],)*2,(checks,count)
                        with (s.T/'proof.jsonl')""").replace('dict(seq=idx,','dict(checked=count,seq=idx,')
compile(txt,'direct_run.py','exec')
P('direct_run.py').write_text(txt)
