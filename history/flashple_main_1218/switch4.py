"""Generate measurement-only code. Never applied to the native PR patch."""
import shutil,ast
from pathlib import Path as P
D=P.cwd(); U=D.parent
t=D/'switch'/'vllm'
shutil.copytree(D/'candidate'/'vllm',t,symlinks=True)
nv='models/qwen4_exp/nvidia/'
def read(repo,file):
    return (repo/'vllm'/nv/(file+'.py')).read_text()
def write(file,s):
    path=t/nv/(file+'.py')
    assert not path.is_symlink()
    compile(s,str(path),'exec')
    path.write_text(s)
def get(s,name):
    node,=[n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.FunctionDef) and n.name==name]
    return ''.join(s.splitlines(True)[node.lineno-1:node.end_lineno])
def replace(s,anchor,new):
    assert s.count(anchor)==1,anchor
    return s.replace(anchor,new)
pr=U/'upstream'
ng='ngram_embedding'; ms='model_state'
b=read(pr,ng);a=read(D/'main',ng);d=read(D/'candidate',ng)
d=replace(d,'logger = init_logger(__name__)', 'from concurrent.futures import Future, ThreadPoolExecutor\n'+b[b.index('logger = init_logger'):b.index('__all__')])
new=get(d,'_gather_host_rows').replace('def _gather_host_rows','def _candidate')
new+=get(a,'_gather_host_rows').replace('def _gather_host_rows','def _main')
for fn in ['copy_next_ids_to_host','_distinct_ids','_take_next_read','start_next_read','_gather_host_rows']:
    new+=get(b,fn).replace('def _gather_host_rows','def _pr')
new+="""
    def _gather_host_rows(self,ids):
        if self.lab_mode==0:return self._main(ids)
        if self.lab_mode==1:return self._pr(ids)
        return self._candidate(ids)
"""
d=replace(d,get(d,'_gather_host_rows'),new)
x='        self._shards:'
d=replace(d,x,"""        self._overlap=True
        self.lab_mode=0
        self._next_read=None
        self._next_ids=torch.empty_like(self._host_ids)
        self._next_rows={k:torch.empty_like(v) for k,v in self._distinct_rows.items()}
"""+x)
d+='\n'+get(b,'stage_host_rows').replace('def stage_host_rows','def stage_pr')
write(ng,d)
d=read(D/'candidate',ms);b=read(pr,ms)
d=replace(d,'from .flashple import plan',"""from .flashple import plan
from .ngram_embedding import stage_pr
import numpy as np
from labcontrol import note""")
old=get(d,'prepare_inputs')
switch="""            mode=note(input_batch)
            for _,emb in self.host_staged_modules:
                if emb.lab_mode!=mode:
                    assert emb._next_read is None and emb.forecast.pending is None
                emb.lab_mode=mode
                emb.forecast.packed=(mode==3)
            prediction=None
            if mode==1:
                prediction=self._predict_next_chunk(input_batch,req_states)
            elif mode>=2:
                prediction=plan(input_batch,req_states,self.ngram_context_len,self.ngram_eos_token_id)
            dispatch=stage_pr if mode==1 else stage_host_rows
            dispatch(self.host_staged_modules,input_batch.input_ids,query_start_loc,ngram_context,prediction)
"""
d=replace(d,old,get(b,'_predict_next_chunk')+'\n'+old[:old.index('            prediction = None')]+switch+old[old.index('        model_inputs.update('):])
write(ms,d)
print('SWITCH_READY')
