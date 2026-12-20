"""Compute within-config paired medians. Skip incomplete cases, never pool trials."""
from pathlib import Path as P
import json,csv,collections,statistics as st,math,os,time
def load(f):return json.loads(f.read_text())
def lines(f):return [json.loads(x) for x in f.read_text().splitlines() if x.endswith('}')]
def save(fn,rows):
 if not rows:return
 tmp=P(fn+'.writing')
 with tmp.open('w',newline='') as f:
  c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
 tmp.replace(fn)
def med(xs):return round(st.median(xs),4)
def q95(xs):return sorted(xs)[math.ceil(len(xs)*.95)-1]
def ratio(x,y):return 100*(1-x/y)
def report():
 out=[];pairs=[];checks={}
 for lab,D in [('P27',P('adapt')),('P28',P('serving'))]:
  if not (D/'plan.json').exists():continue
  service=lab=='P28'
  if service:
   if not (D/'timings.jsonl').exists():continue
   rows=lines(D/'timings.jsonl')
  for j in load(D/'plan.json'):
   key=j['tag'];f=D/'runs'/key
   if key.startswith('smoke') or not ((D/(key+'.ok')) if service else (f/'ok')).exists():continue
   modes=['pr','ordered','partial'] if service else j['arms']
   name='arm' if service else 'mode'
   rr=[x for x in rows if x['tag']==key] if service else lines(f/'raw.jsonl')
   idx={(x['rep'],x[name]):x for x in rr}
   assert len(rr)==len(idx)==len(modes)*(j['pairs']+3)
   for m in modes:
    w=idx[-3,m]['workers']
    if service:
     assert all(v['checks']==v['calls']>0 and v['direct'] and not v['failed'] for v in w)
    else:
     assert all(0<v['shadow']==v['captures'] for v in w)
     assert all(x['same_output'] and x['same_schedule'] for x in rr)
   for m,b in ([(m,'pr') for m in modes[1:]]+([('partial','ordered')] if service else [('adaptive','auto')])):
    a=[idx[i,m] for i in range(j['pairs'])];ref=[idx[i,b] for i in range(j['pairs'])]
    save1=[ratio(x['ms'],y['ms']) for x,y in zip(a,ref)]
    save2=[ratio(x['ttft'],y['ttft']) for x,y in zip(a,ref)]
    same=[x['digests' if service else 'digest']==y['digests' if service else 'digest'] for x,y in zip(a,ref)]
    if service:assert all(w['direct'] and not w['failed'] for r in a for w in r['workers'])
    for i,(x,y) in enumerate(zip(a,ref)):
     pairs.append(dict(lab=lab,tag=key,arm=m,ref=b,rep=i,ms=x['ms'],ref_ms=y['ms'],ttft=x['ttft'],ref_ttft=y['ttft'],
                       saved=save1[i],ttft_saved=save2[i],same_digest=same[i]))
    out.append(dict(lab=lab,tag=key,arm=m,ref=b,source=j['source'],length=j['length'],batch=j['batch'],budget=j.get('budget',1024),
        arrival=j.get('arrival',j.get('gap')),new=j['new'],choice=a[0].get('choice',m),ms=med([x['ms'] for x in a]),ref_ms=med([x['ms'] for x in ref]),
        saved=med(save1),wins=sum(x>0 for x in save1),n=len(a),ttft_saved=med(save2),
        p95_saved=round(ratio(q95([t for x in a for t in x['ttfts']]),q95([t for x in ref for t in x['ttfts']])),4),
        output_diff=len(a)-sum(same),issued=sum(x['workers'][0].get('issued',0) for x in a),
        exact=sum(x['workers'][0].get('exact',0) for x in a),partial=sum(x['workers'][0].get('partial',0) for x in a)))
 save('paired.csv',pairs);save('by_config.csv',out)
 summary=[]
 for lab,m,b in sorted({(x['lab'],x['arm'],x['ref']) for x in out}):
  data=[x for x in out if (x['lab'],x['arm'],x['ref'])==(lab,m,b)]
  def md(k):return med([x[k] for x in data])
  summary.append(dict(lab=lab,arm=m,ref=b,n=len(data),wins=sum(x['saved']>0 for x in data),saved=md('saved'),ttft=md('ttft_saved'),p95=md('p95_saved'),
      worst=min(x['saved'] for x in data),best=max(x['saved'] for x in data),digest_diff=sum(x['output_diff'] for x in data),
      partial=sum(x['partial'] for x in data),choices=dict(collections.Counter(x['choice'] for x in data))))
 save('overall.csv',summary)
 for row in summary:print(row)
if __name__=='__main__':report()
