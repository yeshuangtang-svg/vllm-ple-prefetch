"""Rank-local inclusive timers in ms. Never sum ranks or nested intervals."""
import json,collections,statistics as st,csv
from pathlib import Path as P
F=P('fixed')
def read(f):return [json.loads(x) for x in (F/f).read_text().splitlines()] if (F/f).exists() else []
def write(f,rows):
 if rows:
    with (F/f).open('w',newline='') as h:
        w=csv.DictWriter(h,lineterminator='\n',fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
q=read('quality.jsonl')
for rank in range(2):
 errors=collections.defaultdict(list)
 for v in read(f'errors{rank}.jsonl'):errors[v['seq']].append(v)
 for row in q:
    vals=errors[row['seq']]
    for k in ['maxerr','mean_kl','invalid_changed','top1_changed','nan']:
        row[f'r{rank}_max_{k}']=max((z[k] for z in vals if z.get(k)!=None),default=None)
write('checks.csv',q)
meta={v['seq']:v for v in read('profile.jsonl') if v['rep']>=0}
profiles=[]
for rank in range(2):
 groups=collections.defaultdict(collections.Counter)
 for seq,step,lane,label,t,e,cpu in read(f'cpu{rank}.jsonl'):
    if seq not in meta:continue
    counter=groups[seq]
    counter[lane+'_'+label]+=(e-t)/1e6
    counter['thread_cpu_'+lane+'_'+label]+=cpu/1e6
    if lane=='fg' and label in ('_gather_host_rows','start_next_read'):counter['foreground_ms']+=(e-t)/1e6
 for seq,m in meta.items():
    if not groups[seq]:continue
    profiles.append(dict(tag=m['tag'],arm=m['arm'],rank=rank,rep=m['rep'],seq=seq,quiet=m['quiet'],ttft=st.median(m['ttft']),ms=m['ms'],
        extra_read=max(0,m['after'][1]-m['before'][1]-(m['after'][4]-m['before'][4])),**groups[seq]))
write('timers.csv',profiles)
totals=[]
for tag in sorted(set(x['tag'] for x in profiles)):
 for rank in [0,1]:
    a={(x['rep'],x['arm']):x for x in profiles if x['rank']==rank and x['tag']==tag}
    keys=sorted(set(k for k,b in a if (k,0) in a and (k,1) in a))
    if not keys:continue
    for name in ['foreground_ms','fg__gather_host_rows','fg_start_next_read','fg__take_next_read','fg__distinct_ids','fg_search','fg_miss_index','fg_merge_hit','fg_scatter','fg_direct_copy','fg__read_rows','bg_reader_job','bg__read_rows','bg_prepack','bg__distinct_ids','ttft','ms']:
        x=[a[k,0].get(name,0) for k in keys];y=[a[k,1].get(name,0) for k in keys]
        totals.append(dict(tag=tag,rank=rank,name=name,pairs=len(keys),pr_ms=st.median(x),native_ms=st.median(y),paired_delta_ms=st.median(u-v for u,v in zip(x,y))))
write('cpu_summary.csv',totals)
print('verified records',len(q),'rank runs',len(profiles),'engine_complete',(F/'complete').exists())
