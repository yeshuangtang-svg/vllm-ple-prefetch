from conf import tree
import fcntl,sys,os,shutil,time,json,traceback,subprocess as sp
from pathlib import Path as P
D=P.cwd()
U=D.parent
def audit(arm):
    pkg=D/('audit_'+arm)/'vllm'
    shutil.copytree(tree(arm)/'vllm',pkg,symlinks=True)
    def edit(path,fn):
        f=pkg/path
        assert not f.is_symlink() and f.resolve().is_relative_to(pkg.resolve())
        text=fn(f.read_text())
        compile(text,str(f),'exec')
        f.write_text(text)
    def intercept(s):
        anchor='        if self.masked_token_ids is not None:\n            logits.index_fill_'
        assert s.count(anchor)==1
        return s.replace(anchor,'        from probe4 import capture\n        capture(logits, global_input_batch)\n'+anchor)
    edit('v1/worker/gpu/model_runner.py',intercept)
    edit('models/qwen4_exp/nvidia/ngram_embedding.py',
         lambda s:s+'\nfrom probe4 import attach\nattach(Qwen4ExpPLEDiskOffloadEmbedding)\n')

    def mark(s):
        anchor='        if self.host_staged_modules:\n'
        assert s.count(anchor)==1
        return s.replace(anchor,anchor+'            for _,emb in self.host_staged_modules:\n                emb.audit_n=int(input_batch.num_scheduled_tokens[:input_batch.num_reqs].sum())\n')
    edit('models/qwen4_exp/nvidia/model_state.py',mark)

if __name__=='__main__':
    kind=sys.argv[1]
    for arm in sys.argv[2:]:
        root=D/'results'/kind/arm
        root.mkdir(parents=True)
        control=root/'control'
        control.write_bytes(bytes(16384))
        if not (D/('audit_'+arm)).exists():audit(arm)
        env=os.environ.copy()
        env.update(PYTHONPATH=str(D/('audit_'+arm))+':'+env['PYTHONPATH'],PLE_PAGE=str(control),VLLM_ENABLE_V1_MULTIPROCESSING='0')
        print('START',kind,arm,time.strftime('%F %T'),flush=True)
        sp.run([sys.executable,'-u','verify4.py',kind,arm],env=env,check=True)
        print('END',kind,arm,time.strftime('%F %T'),flush=True)
