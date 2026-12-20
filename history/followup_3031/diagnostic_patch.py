from pathlib import Path as P
import os
D=P.cwd()
def patch(pkg):
    f=pkg/'v1/core/sched/scheduler.py'
    s=(P(os.environ['U'])/'upstream/vllm/v1/core/sched/scheduler.py').read_text()
    assert f.resolve().is_relative_to(pkg.resolve())
    needle='        return scheduler_output\n'
    assert s.count(needle)==1
    s=s.replace(needle,'''        if scheduler_output.num_scheduled_tokens:
            _record_ple_schedule(self,scheduler_output)
'''+needle)
    s+="""
def _record_ple_schedule(s,z):
    import struct
    if not hasattr(s,'_ple_mapping'):
        import os,mmap
        with open(os.environ['PLE_PAGE'],'rb') as h:
            s._ple_mapping=mmap.mmap(h.fileno(),0,access=mmap.ACCESS_READ)
    seq=struct.unpack_from('<Q',s._ple_mapping,0)[0]
    if not seq & 4:return
    import hashlib, json, os
    steps=[]
    for key,count in z.num_scheduled_tokens.items():
        req=s.requests[key]
        identity=hashlib.sha256(bytes(str(list(req.prompt_token_ids)),encoding='utf8')).hexdigest()
        steps.append([identity,count])
    with open(os.environ['PLE_TRACE'],'a') as h:
        h.write(json.dumps([seq,steps])+chr(10))
"""
    compile(s,str(f),'exec')
    f.write_text(s)
