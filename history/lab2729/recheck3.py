"""Read original + repaired evidence without changing trial data."""
from pathlib import Path
import json,csv,collections,sys
L=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def analyze(root):
    rows=[json.loads(line) for line in (root/'raw.jsonl').read_text().splitlines() if line.endswith('}')]
    ref={r['rep']:r for r in rows if r['mode']=='pr'}
    values=collections.defaultdict(set)
    data=[]
    for r in rows:
        values[json.dumps(r['trace'])].add(r['digest'])
        if r['mode']=='pr' or r['rep']<0 or r['rep'] not in ref:continue
        s=ref[r['rep']]
        data.append((r['trace']==s['trace'],r['digest']==s['digest']))
    out=dict(comparable=sum(x for x,y in data),mismatch=sum(x and not y for x,y in data),
        different_schedule=sum(not x for x,y in data),unstable_traces=sum(len(x)>1 for x in values.values()))
    return out,[x for x in rows if x['rep']==-3]
def summary():
    table=[];steps=[]
    for j in read(L/'plan3.json'):
        if not j.get('v3'):continue
        key=j['base_tag'];root=L/'runs'/j['tag'];prev=L/'runs'/key
        if not (prev/'raw.jsonl').exists():continue
        old,old_pre=analyze(prev)
        state='passed' if (root/'ok').exists() else 'failed' if (root/'error').exists() else 'running' if root.exists() else 'pending'
        record=dict(case=key,run=j['tag'],state=state,original_mismatch=old['mismatch'],original_comparable=old['comparable'],old_unstable_traces=old['unstable_traces'],
            topk='stable' if j.get('stable') else 'native',input_sha_match='',comparable='',mismatch='',different_schedule='',unstable_traces='',independent_checks='',independent_errors='',live_errors='',padding_changes='',qsa_min_calls='')
        table.append(record)
        if not (root/'raw.jsonl').exists():continue
        new,pre=analyze(root)
        record.update(new)
        record['input_sha_match']=read(prev/'case.json')['sha']==read(root/'case.json')['sha']
        assert record['input_sha_match']
        if not pre:continue
        checks=errors=live_errors=pad=0
        for r in pre:
            for rank,w in enumerate(r['workers']):
                for i,x in enumerate(w['audit']):
                    checks+=1;errors+=not x['verified']
                    same=r['trace']==pre[0]['trace']
                    y=pre[0]['workers'][rank]['audit'][i] if same else {}
                    live=same and (x['ids']!=y['ids'] or x['data']!=y['data'])
                    change=same and x['pad_data']!=y['pad_data']
                    pad+=change;live_errors+=live
                    if live or change or not x['verified']:
                        steps.append(dict(case=key,mode=r['mode'],rank=rank,step=i,live=x['live'],staged=x['total'],live_diff=live,pad_diff=change,independent_read=x['verified']))
        record.update(independent_checks=checks,independent_errors=errors,live_errors=live_errors,padding_changes=pad,qsa_min_calls=min(w['qsa_calls'] for r in pre for w in r['workers']))
    for name,rows in [('recheck.csv',table),('row_diff.csv',steps)]:
        if rows:
            q=L/(name+'.part')
            with q.open('w') as f:
                c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
            q.replace(L/name)
    print(collections.Counter(r['state'] for r in table))
    for x in table[:3]:print(x)
if __name__=='__main__':summary()
