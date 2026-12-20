from pathlib import Path as P
import json,statistics as st,collections,csv
groups=collections.defaultdict(list)
for p in P("profiling").glob("rank*.jsonl"):
 for line in p.read_text().splitlines():
  r=json.loads(line)
  groups[int(r['case'].split('-')[0]),r['mode'],r['case'],r['rank']].append(r)
assert len(groups)==40
w=[]
for (n,m,key,i),v in sorted(groups.items()):
 assert len(v)==n//8192-1 and all(x['n']==8192 for x in v)
 if m=='packed':assert all(not x['miss'] for x in v)
 row=dict(n=n,mode=m,rep=int(key.split('-')[1]),rank=i,chunks=len(v),extra_mib=max(x['extra_bytes'] for x in v)/1048576)
 for col in ('wait','match_gather','bg','pack','gaps'):
  row[col+'_ms']=sum(x[col+'_ns'] for x in v)/1e6
 row['foreground_ms']=row['wait_ms']+row['match_gather_ms']
 w.append(row)
with open('profile.csv','w',newline='') as f:
 c=csv.DictWriter(f,w[0].keys());c.writeheader();c.writerows(w)
for n in (32768,131072):
 for m in ('async','packed'):
  print(n,m,{k:round(st.median(x[k] for x in w if x['n']==n and x['mode']==m),3) for k in list(w[0])[5:]})
