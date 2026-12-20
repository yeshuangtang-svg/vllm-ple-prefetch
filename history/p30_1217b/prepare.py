import os,shutil,json,subprocess as sp
from pathlib import Path as P
D=P.cwd()
U=D.parent
F=D/'fixed'
F.mkdir(exist_ok=True)
assert not (F/'runs.jsonl').exists()
(F/'control').write_bytes(bytes(16384))
src=U/'native_3233/impl/vllm'
v=D/'serve_fixed/vllm'
if not v.exists():shutil.copytree(src,v,symlinks=True)
def change(rel,edits):
    s=(src/rel).read_text()
    for a,b in edits:
        assert s.count(a)==1,(rel,a)
        s=s.replace(a,b)
    f=v/rel
    assert f.resolve().is_relative_to(v.resolve()) and not f.is_symlink()
    compile(s,str(f),'exec')
    f.write_text(s)
p='models/qwen4_exp/nvidia/'
assert 'class _PrefetchedRows' in (v/p/'ngram_embedding.py').read_text()
change('v1/worker/gpu/states.py',[('        self.req_id_to_index[req_id] = req_idx','        from cpu30 import remember\n        remember(self,req_idx,all_token_ids)\n        self.req_id_to_index[req_id] = req_idx'),('        self.free_indices.append(req_idx)','        from cpu30 import forget\n        forget(self,req_idx)\n        self.free_indices.append(req_idx)')])
s=(src/p/'model_state.py').read_text()
a=s.index('            next_chunk = (')
b=s.index('        model_inputs.update(',a)
change(p+'model_state.py',[(s[a:b],'            from cpu30 import stage\n            stage(self,input_batch,req_states,query_start_loc,ngram_context,stage_host_rows)\n'),('        self.host_staged_modules = [','        from trace28 import install_stable\n        install_stable()\n        self.host_staged_modules = [')])
a='        if self.masked_token_ids is not None:\n            logits.index_fill_'
change('v1/worker/gpu/model_runner.py',[(a,'        from trace28 import capture\n        capture(logits, global_input_batch)\n'+a)])
src=U/'closeout_p28_1217'
for f in ['env.sh','plan.json','common.py','fixed/cfg.json']:
    shutil.copyfile(src/f,D/f)
(D/'trace28.py').write_text((src/'trace28.py').read_text().replace('seq&2','seq&16'))
sp.run(['gcc','-O3','-fPIC','-shared','hash.c','-o','hash.so'],check=True)
print('P30 ready',flush=True)
