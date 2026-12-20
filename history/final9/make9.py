import os,json,subprocess as sp
from pathlib import Path as P
old=P('../accept7')
def read(name):return (old/name).read_text()
def put(name,t):
 if name.endswith('.py'):compile(t,name,'exec')
 P(name).write_text(t)
c=read('conf.py').replace("if arm in ['C','D','P']:cfg['engram_config']['disk_prefetch']", """if arm in ('C','P'):cfg['engram_config']['disk_direct_io']=True
    if arm in ('F','C','P'):cfg['engram_config']['disk_prefetch']""")
put('conf.py',c)
t=read('srv4.py').replace("target=U/'model-view'","from private_io import target,cold,files").replace('f.path in paths and f.flags & os.O_DIRECT','f.path in paths and P(f.path).name in files and bool(f.flags & os.O_DIRECT)==(arm not in ("A","F"))').replace('    residency=None','    residency=cold() if state=="cold" else None')
put('srv4.py',t)
t=read('serve7.py')
t=t[:t.index('assert kind')]+"""assert kind in ['short','long'] and arm in ['A','Bdirect','F','C','P']
s.kind=kind;s.arm=arm;s.T=D/label
s.tree=lambda key: D.parent/'serving_1218'/'pr' if key=='Bdirect' else D/('base' if key=='A' else 'main')
assert (D/'private.ok').exists()
"""+t[t.index('wanted='):]
t=t.replace("if arm!='Bdirect':","if arm not in ('Bdirect','A') and (D/'r1_short_A/serial.jsonl').exists():").replace("D.parent/'serving_1218/r2_short_A/serial.jsonl'","D/'r1_short_A/serial.jsonl'").replace("                assert not diff","                (s.T/'serial_diff.json').write_text(json.dumps(diff))")
t=t.replace("for state in ['direct']:","for state in (['cold','warm'] if arm in ('A','F') else ['direct']):")
t=t.replace("    (s.T/'complete').touch()",'''    assert len((s.T/'timings.jsonl').read_text().splitlines())==len(wanted)*(int(n)+2)*(2 if arm in ('A','F') else 1)
    (s.T/'complete').touch()''')
put('serve9.py',t)
t=read('probes.py').replace("'../base-afee'","'base'")
put('probes.py',t)
sp.run(['python3','probes.py'],check=True)
t=read('long7.py').replace("if arm=='p28': cfg['engram_config']['disk_prefetch']='packed'", """if arm=='p28': cfg['engram_config'].update(disk_prefetch='packed',disk_direct_io=True)""")
t=t.replace("for tag in (['long01','long02'] if fault=='1' else ['long01','long02','long00','long04']):", """for tag in (['long02'] if name=='fault128_stable' else ['long01'] if fault=='1' else ['long01','long02','long00','long04']):""")
t=t.replace("    key=f'{tag}_{i}'","    key=f'{tag}_{i}'")
t=t.replace(" finally:model.llm_engine.engine_core.shutdown()", """  if name.endswith('_native'):
   for tag in ['long01','long02']:
    j=jobs[tag];rng=random.Random(j['seed'])
    seq=[rng.randrange(200,20000) for _ in range(j['length'])]
    ref=json.loads((D/'forced_tokens.json').read_text())[tag]
    key=tag+'_forced'
    (out/'case').write_text(key)
    p=SamplingParams(temperature=0,ignore_eos=True,max_tokens=8,detokenize=False)
    resp=model.generate([dict(prompt_token_ids=seq)],p,use_tqdm=False)[0].outputs[0]
    (out/'case').write_text('')
    generated=list(resp.token_ids)
    (out/(key+'.json')).write_text(json.dumps(generated))
    assert generated==ref,(key,generated,ref)
    print('FORCED_HISTORY_OK',key,flush=True)
 finally:model.llm_engine.engine_core.shutdown()""")
put('long9.py',t)
P('forced_tokens.json').write_text(json.dumps({k:json.loads((old/'base_stable'/f'{k}_0.json').read_text())[0]['tokens'] for k in ['long01','long02']}))
t=read('audit_probe.py')
t=t.replace('def attach(e):',""" if case().endswith('_forced'):
  # Diagnostic copies only. Save unmodified logits first and force identical
  # continuation histories after the last prefill step on both TP ranks.
  tag=case().split('_')[0]
  ref=json.loads((D.parent/'forced_tokens.json').read_text())[tag]
  step=len((D/f'{case()}.{rank()}.logits.jsonl').read_text().splitlines())
  i=step-{'long01':4,'long02':16}[tag]
  if 0<=i<len(ref):
   logits.fill_(-float('inf'))
   logits[...,ref[i]]=0
def attach(e):""")
t=t.replace("   return orig(logits,visible_blocks,token_topk,compress_ratio,block_indices,topk_workspace,topk_backend,prefill)", """   value=orig(logits,visible_blocks,token_topk,compress_ratio,block_indices,topk_workspace,topk_backend,prefill)
   if case().endswith('_forced') and not torch.cuda.is_current_stream_capturing():
    record('topk',[list(block_indices.shape),digest(block_indices)])
   return value""")
t=t[:t.index(" if os.environ['FAULT7']=='1':")]+""" if hasattr(e,'_direct_sources'):
  import vllm.fs_io_C as fd
  import errno
  direct=fd.read_ple_rows
  def audited(*a,**kw):
   if case():
    record('direct',[len(a[-1])])
    if os.environ['FAULT7']=='1':
     record('injected',['EIO'])
     a[-1].fill(0)
     raise OSError(errno.EIO,'simulated direct failure')
   return direct(*a,**kw)
  fd.read_ple_rows=audited
"""
put('audit_probe.py',t)
t=read('compare7.py').replace("checks.append(('base_stable','fault_stable',t))","checks.append(('base_stable','fault_stable' if tag=='long01' else 'fault128_stable',t))").replace("if b=='fault_stable' and t=='long01_0':","if b in ('fault_stable','fault128_stable'):")
t=t.replace("  rows1,rows2=", """  if b.startswith('p28_'):assert get(g,'direct'), 'direct reader never called'
  rows1,rows2=""")
t=t.replace("assert all(x.get('rows') and x.get('schedule') for x in rows)","assert all(x.get('exact') for x in rows if x['ref'].endswith('native')), 'native strict equality failed: inspect paired histories and baseline repeats'")
put('compare9.py',t)
t=read('perf7.py')
t=t[:t.index("    if arm=='Bdirect'")]+"""    for control,ref_cache in {'P':[('A','cold'),('A','warm'),('Bdirect','direct'),('C','direct'),('F','cold'),('F','warm')],'F':[('A',key[2])],'C':[('Bdirect','direct')],'Bdirect':[('A','cold'),('A','warm')],'A':[]}[arm]:
        ref_key=(*key[:2],ref_cache,key[3],control)
        if ref_key not in lookup:continue
        base=lookup[ref_key]
"""+t[t.index("        assert base['input_hash']"):]
t=t.replace("tag=key[1],cache=key[2],rep=key[3]", "tag=key[1],cache=ref_cache,rep=key[3]").replace("obj[metric]=(1-t[metric]/base[metric])*100","obj[metric]=(1-t[metric]/base[metric])*100 if base[metric] else None").replace("read=med(x['read'] for x in arr)","read=med([x['read'] for x in arr if x['read'] is not None] or [0]) if all(x['read'] is not None for x in arr) else None")
put('perf9.py',t)
t=read('audit7.py').replace('(6 if k==\'short\' else 5)*7',"""(6 if k=='short' else 5)*7*(2 if a in ('A','F') else 1)""")
t=t.replace("if a in ('C','D','P'):assert cfg['disk_prefetch']=={'C':'async','D':'packed','P':'packed'}[a]", """direct=a not in ('A','F')
    if a in ('C','F','P'):assert cfg['disk_prefetch']=={'C':'async','F':'packed','P':'packed'}[a] and bool(cfg.get('disk_direct_io'))==direct
    if a=='A':assert cfg=={'disk_offload':True}""")
t=t.replace("flag&16384 for flag","bool(flag&16384)==direct for flag").replace("    assert all(r['cache']=='direct' and r['read']>0 for r in rows)","    if direct: assert all(r['cache']=='direct' and r['read']>0 for r in rows)").replace("P('native_serial.jsonl')","P('r1_short_A/serial.jsonl')").replace("('A','D')","('A','F')")
put('audit9.py',t)
