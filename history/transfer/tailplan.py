import json,itertools
from pathlib import Path
def test(l,c,window,d,op,sm=False):
 tag=('sm_' if sm else '')+f'P26_{op}_l{l}_w{window}_d{d}_c{c}'
 return dict(job=tag,study='P26',batch=1,lens=[l],chunk=c,budget=c,threads=16,new=1,docs=[d*3+{2048:0,4096:1,8192:2}[l]],at=[0],share=0,edit=100,op=op,window=window,smoke=sm,pairs=1 if sm else 10,modes=['plain','tail'])
jobs=[test(2048,512,1056,0,x,True) for x in ('insert','delete','replace')]
for l,c,w in [(4096,512,2112),(4096,512,1056),(2048,512,1056),(8192,1024,2112),(4096,1024,2112)]:
 for d,op in itertools.product((0,2,1,3),('replace','insert','delete','negative','same')):
    jobs.append(test(l,c,w,d,op))
P=Path('tail.plan.json')
assert not P.exists()
q=P.with_suffix('.tmp');q.write_text(json.dumps(jobs));q.replace(P)
