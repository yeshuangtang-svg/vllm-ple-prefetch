import json,csv,hashlib,sys,re
from pathlib import Path as P
from collections import Counter, defaultdict
def lines(path):return [json.loads(line) for line in path.read_text().splitlines()]
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def metric(path,key):return sum(float(l.split()[-1]) for l in path.read_text().splitlines() if l.startswith('vllm:'+key))
s={}; arms={}; data={}
for complete in sorted(P('.').glob('r[12]_*_*/complete')):
    d=complete.parent;b,k,a=d.name.split('_')
    rows=lines(d/'timings.jsonl')
    assert len(rows)==(6 if k=='short' else 5)*7*(2 if a in ('A','F') else 1)
    cmd=json.loads((d/'command.json').read_text())
    log=(d/'serve.log').read_text(errors='replace')
    assert 'Using Triton/FLA GDN prefill kernel' in log,d
    assert 'Breakable CUDA graph enabled' in log,d
    assert ('PLE disk offload reads rows with O_DIRECT (io_uring' in log)==(a=='Bdirect'),d
    assert '--disable-prefix-caching' in cmd and '--no-async-scheduling' in cmd
    cfg=json.loads(cmd[cmd.index('--engram-config')+1])
    assert cfg['disk_offload']
    direct=a not in ('A','F')
    if a in ('C','F','P'):assert cfg['disk_prefetch']=={'C':'async','F':'packed','P':'packed'}[a] and bool(cfg.get('disk_direct_io'))==direct
    if a=='A':assert cfg=={'disk_offload':True}
    fds=lines(d/'direct.jsonl')
    assert len(fds)==2 and all(len(v['files'])==11 and all(bool(flag&16384)==direct for flag in v['flags']) for v in fds)
    if direct: assert all(r['cache']=='direct' and r['read']>0 for r in rows)
    if a in ('B','Bdirect'):assert cfg['disk_offload_overlap'] and cfg['disk_offload_reader']==('auto' if a=='Bdirect' else 'buffered')
    err=[line[:220] for line in log.splitlines() if any(x in line for x in ('PLE direct open unavailable','PLE direct read failed','PLE lookahead failed','PLE overlap read failed','reads through the page cache:',' ERROR '))]
    ms={key:metric(d/'end.metrics',key)-metric(d/'start.metrics',key) for key in ('num_preemptions_total','request_success_total','prefix_cache_hits_total','generation_tokens_total','prompt_tokens_total')}
    nreq=sum(len(r['responses']) for r in rows)+ (37 if (d/'serial.jsonl').exists() else 0)
    assert all(r['resident'][0]/r['resident'][1]<.015 for r in rows if r['cache']=='cold')
    for r in rows:
        if r['rep']<0:continue
        for i,z in enumerate(r['responses']):
            if 'output' in z:assert digest(z['output'])==z['digest']
            key=(k,r['tag'],i)
            data.setdefault(a,{}).setdefault(key,set()).add(z['digest'])
    s[d.name]=dict(expected=nreq,metrics=ms,err=err,cfg=cfg,staged=True)
    if err or ms['num_preemptions_total'] or nreq!=ms['request_success_total']:print('REVIEW',d,ms,nreq,err[:2])
    if (d/'serial.jsonl').exists():
        rr=lines(d/'serial.jsonl')
        assert len(rr)==37
        arms[a]={(z['tag'],z['i']):(z['input'],z['output']) for z in rr}
ref=lines(P('r1_short_A/serial.jsonl'))
arms['A']={(z['tag'],z['i']):(z['input'],z['output']) for z in ref}
comparisons={}
for a,b in [('A','F'),('A','P'),('A','S'),('A','C'),('Bdirect','P')]:
    if a not in arms or b not in arms:continue
    t=arms[a];u=arms[b]
    assert all(t[k][0]==u[k][0] for k in t)
    matches=dict(requests=len(t),first=sum(t[k][1][0]==u[k][1][0] for k in t),exact=sum(t[k][1]==u[k][1] for k in t),tokens=sum(len(z[1]) for z in t.values()),same=sum(x==y for k in t for x,y in zip(t[k][1],u[k][1])))
    comparisons[a+'_'+b]=matches
    print(a,b,matches)
out={}
for a in data:
    for kind in ('short','long'):
        rows={k:v for k,v in data[a].items() if k[0]==kind}
        if not rows:continue
        out[a+'_'+kind]=dict(n=len(rows),variable=sum(len(v)>1 for v in rows.values()),overlap_P=sum(bool(v&data.get('P',{}).get(k,set())) for k,v in rows.items()))
print('configs',len(s),'preemptions',sum(y['metrics']['num_preemptions_total'] for y in s.values()),'all requests incl warmup',sum(y['expected'] for y in s.values()))
P('audit.json').write_text(json.dumps(dict(servers=s,serial=comparisons,concurrent=out),indent=2))
