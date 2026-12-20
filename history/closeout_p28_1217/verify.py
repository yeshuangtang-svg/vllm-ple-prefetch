import json, csv,collections,statistics as st
from pathlib import Path as P
F=P('fixed')
def load(f):return [json.loads(x) for x in (F/f).read_text().splitlines()]
def write(f,rows):
 with open(f,'w',newline='') as h:
  w=csv.DictWriter(h,lineterminator='\n',fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
runs={x['seq']:x for x in load('runs.jsonl')}
q=load("quality.jsonl")
p=load('profile.jsonl')
assert len(runs)==196 and len(q)==52 and len(p)==118
labels={'long01':'1x32K','long02':'1x128K','long04':'4x32K','long00':'1x8K'}
steps=collections.defaultdict(list);errors=collections.defaultdict(list);cpu=collections.defaultdict(collections.Counter)
for r in [0,1]:
 ids={}
 for seq,typ,*data in load(f'steps{r}.jsonl'):
  steps[seq,r,typ].append(data)
  if typ=='rows':assert ids.setdefault(data[1],data[2])==data[2]
 for x in load(f'errors{r}.jsonl'):
  errors[x['seq'],r].append(x)
 for seq,step,lane,name,t,end,c in load(f'cpu{r}.jsonl'):
  assert not seq&4
  if lane=='fg' and name in ['_gather_host_rows','start_next_read']:
   cpu[seq,r]['fg']+=(end-t)/1e6
  cpu[seq,r][lane+'_'+name]+=(end-t)/1e6
 print('rank',r,'unique ID sequences',len(ids))
for x in q:
 a,b=x['ref'],x['seq']
 assert x['schedule']==(runs[a]['trace']==runs[b]['trace'])
 assert x['tokens']==(runs[a]['output']==runs[b]['output'])
 for typ in ['rows','logits']:
  assert x[typ]==all(steps[a,r,typ]==steps[b,r,typ] for r in [0,1])
 for i in [a,b]:
  assert all(w[1]==w[2]>0 for w in runs[i]['workers'])
  assert all(len(errors[i,r])==len(steps[i,r,'logits']) for r in [0,1])
print('independent row checks',sum(w[2] for x in runs.values() for w in x['workers']))
out=[]
for tag,label in labels.items():
 for stable in [True,False]:
  for arm in [0,1]:
   z=[x for x in q if x['tag']==tag and x['arm']==arm and x['stable']==stable]
   assert len(z)==3
   e=[y for x in z for r in (0,1) for y in errors[x['seq'],r] if 'maxerr' in y]
   row=dict(case=label,stable=stable,compared='P28' if arm else 'PR_repeat',groups=len(z),**{k:sum(x[k] for x in z) for k in ['schedule','rows','logits','tokens']},checked=len(e),max_abs=max(y['maxerr'] for y in e),max_step_KL=max((y['mean_kl'] for y in e if 'mean_kl' in y),default=None),nan=sum(y['nan'] for y in e),changed_top1=sum(y['top1_changed'] for y in e),same_or_later_rows=all(not x['first_rows'] or (x['first_logits'] and x['first_rows']>x['first_logits']) for x in z))
   print(*row.values())
   out.append(row)
write('equivalence.csv',out)
out=[]
for tag,label in labels.items():
 pairs={(x['rep'],x['arm']):x for x in p if x['tag']==tag and x['rep']>=0}
 assert len(pairs)==24
 clean=[]
 for i in range(12):
  pair=[pairs[i,a] for a in [0,1]]
  if all(x['quiet'] for x in pair) and sum(max(0,x['after'][1]-x['before'][1]-x['after'][4]+x['before'][4]) for x in pair)<8*1024**2:clean.append(i)
 for r in range(2):
  v=[]
  for name in ['ttft','ms','fg','fg__gather_host_rows','fg_start_next_read','fg_merge_hit','fg__distinct_ids','fg_search','fg_miss_index','fg_scatter','fg_direct_copy','fg__take_next_read','fg__read_rows','bg_reader_job','bg_prepack','bg__distinct_ids','bg__read_rows']:
   def get(i,a):
    m=pairs[i,a]
    if name=='ttft':return st.median(m['ttft'])
    if name=='ms':return m['ms']
    return cpu[m['seq'],r][name]
   xy=[(get(i,0),get(i,1)) for i in range(12)]
   savings=[100*(1-y/x) for x,y in xy if x]
   row=dict(case=label,rank=r,metric=name,base=st.median(x for x,y in xy),p28=st.median(y for x,y in xy),paired_ms=st.median(x-y for x,y in xy),save_pct=st.median(savings) if savings else None,wins=sum(x>y for x,y in xy),n=12,clean_n=len(clean))
   if name=='ttft' or name=='fg':print(row)
   out.append(row)
# Check all 136 medians and deltas against the independent summary.
index={(v['case'],v['rank'],v['metric']):v for v in out}
with (F/'cpu_summary.csv').open() as h:
 items=[i for i in csv.DictReader(h) if i['tag']!='smoke']
assert len(items)==len(index)==136
for x in items:
 k=x['name'] if x['name']!='foreground_ms' else 'fg'
 v=index[labels[x['tag']],int(x['rank']),k]
 for a,b in [('pr_ms','base'),('native_ms','p28'),('paired_delta_ms','paired_ms')]:
  assert abs(float(x[a])-v[b])<1e-6,(x,v)
assert all(z['clean_n']==12 for z in out)
assert all(x['schedule'] and x['logits'] and x['tokens'] and x['rows'] and min(x['stable_calls'])>0 for x in q if x['stable'])
assert all(all(len(t)==64 and int(t,16)>=0 for t in x['output']) for x in runs.values())
write('paired_cpu.csv',out)
print('Verified 136 paired CPU/latency rows against fixed/cpu_summary.csv')
