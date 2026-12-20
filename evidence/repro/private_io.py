"""Private shard inodes for repeatable cold-page trials. Never evict shared model files."""
import json,os,shutil,hashlib,time,ctypes,mmap
from pathlib import Path as P
D=P(__file__).resolve().parent
U=D.parent.parent
orig=P(os.environ['PLE_SOURCE']).resolve()
target=D/'bench-view'
files=sorted(set(v for k,v in json.loads((orig/'model.safetensors.index.json').read_bytes())['weight_map'].items() if 'ngram_embedding.shard_' in k))
def copy():
    assert files and shutil.disk_usage(D).free>160*1024**3
    target.mkdir(exist_ok=True)
    meta={}
    for x in sorted(orig.iterdir()):
        y=target/x.name
        if x.name in files:
            assert not y.is_symlink()
            if not y.exists():
                temp=target/(x.name+'.incomplete')
                with x.open('rb') as a,temp.open('wb') as b:
                    shutil.copyfileobj(a,b,8<<20)
                    b.flush();os.fsync(b.fileno())
                temp.rename(y)
            assert y.is_file() and not y.samefile(x) and y.stat().st_size==x.stat().st_size
            def sha(path):
                with path.open('rb') as fh:return hashlib.file_digest(fh,'sha256').hexdigest()
            meta[x.name]=sha(y)
            assert meta[x.name]==sha(x)
            print(x.name,y.stat().st_size,flush=True)
        elif not y.exists():y.symlink_to(x.resolve())
    (D/'private.json').write_text(json.dumps(meta))
def cold():
    assert (D/'private.json').is_file()
    resident=total=0
    lib=ctypes.CDLL(None,use_errno=True)
    for name in files:
        y=target/name
        assert y.resolve().parent==target and not y.samefile(orig/name)
        with y.open('rb') as f:
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY) as view:
                n=(len(view)+4095)//4096
                vec=(ctypes.c_ubyte*n)()
                rc=lib.mincore(ctypes.c_void_p(ctypes.addressof(ctypes.c_ubyte.from_buffer(view))),ctypes.c_size_t(len(view)),vec)
                assert rc==0
                resident+=bytes(vec).count(1);total+=n
    return resident,total
if __name__=='__main__':copy();print(cold())

