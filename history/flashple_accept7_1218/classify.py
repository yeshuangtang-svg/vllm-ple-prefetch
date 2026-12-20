import xml.etree.ElementTree as E,json,sys
from pathlib import Path as P
def results(path):
 x=E.parse(path)
 out={}
 for el in x.iter('testcase'):
  k=el.attrib['classname']+'::'+el.attrib['name']
  out[k]=next((a.tag for a in el if a.tag in ('failure','error','skipped')),'passed')
 return out
def bad(v):return {k for k in v if v[k] in ['failure','error']}
alltests={}
for f in P('.').glob('*.xml'):
 try:
  m=results(f)
  alltests[f.stem]=dict(total=len(m),failed=sorted(bad(m)),passed=sum(a=='passed' for a in m.values()),skipped=sum(a=='skipped' for a in m.values()))
 except E.ParseError:alltests[f.stem]={'error':'xml invalid'}
for suffix in ['full','engram','aux','direct']:
 a='ci_base_'+('full' if suffix=='direct' else suffix)
 b='ci_candidate_'+suffix
 if not all(P(x+'.xml').exists() for x in [a,b]):continue
 l,r=map(lambda k:results(k+'.xml'),[a,b])
 alltests[b].update(also_failed_on_main=sorted(bad(r)&bad(l)),candidate_only=sorted(bad(r)-bad(l)),missing=[k for k in l if k not in r and (suffix!='direct' or 'test_ple.' in k)],new_skips=[k for k in r if r[k]=='skipped' and l.get(k)=='passed'])
 print(b,len(l),len(r),len(bad(r)),len(bad(r)-bad(l)))
P('ci_report.json').write_text(json.dumps(alltests,indent=2))
