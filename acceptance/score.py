"""Offline audit of the serial TP=2 acceptance run. Stdlib only."""
import argparse, csv, hashlib, io, json, math, random, statistics as stats
from pathlib import Path

here = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument('--dir', type=Path, default=here/'results')
p.add_argument('--check',action='store_true')
args = p.parse_args()
d = args.dir
assert __debug__ and args.dir.is_dir()
med = stats.median
cases = {f"{n}k": [1024*n] for n in (2, 8, 16, 32, 64, 128)}
cases.update(mix2=[2048,16384], mix4=[512,2048,4096,16384], mix8=[512,1024,2048,4096]*2)
orders = ['main pr packed async','pr async packed main','packed main async pr']
modes = orders[0].split()
phases = ['cold','replay']
def digest(ns):
    seq = []
    for i,n in enumerate(ns):
        rng=random.Random(34322+(n==131072)+17*i)
        seq.append([rng.randrange(200,20000) for _ in range(n)])
    return hashlib.sha256(json.dumps(seq,separators=(',',':')).encode()).hexdigest()
hashes = {k:digest(ns) for k,ns in cases.items()}
def save(name,items):
    buf = io.StringIO()
    w = csv.DictWriter(buf,fieldnames=list(items[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(items)
    path=d/name
    if args.check:
        assert path.read_bytes()==buf.getvalue().encode(),name
    else:
        path.write_bytes(buf.getvalue().encode())

def interval(rates):
    rng=random.Random(719)
    dist=sorted(med(rng.choices(rates,k=len(rates))) for _ in range(10000))
    return dist[249],dist[9749]

seen={}
end=0
common=None
reject=0
samples=[]
for b,order in enumerate(orders,1):
    for arm in order.split():
        f=d/f"{arm}-{b}"
        meta=json.loads(f.with_suffix('.ok').read_bytes())
        assert meta['arm']==arm and meta['block']==b and meta['visibility']=='4,5'
        assert meta['preemptions']==0 and not meta['read_error']
        assert meta['direct_shards']==([] if arm=='main' else [11,11])
        assert meta['graph'] and meta['async_log'] and meta['io_uring']==(arm=='pr')
        v=meta['args'][:]
        v[v.index('--port')+1]='$PORT'
        cfg=json.loads(v.pop(v.index('--engram-config')+1))
        assert cfg['disk_offload']
        if arm=='main':
            assert cfg=={'disk_offload':True}
        elif arm=='pr':
            assert cfg['disk_offload_overlap'] and cfg['disk_offload_reader']=='auto'
        else:
            assert cfg['disk_direct_io'] and cfg['disk_prefetch']==arm
        assert '--async-scheduling' in v and '--disable-prefix-caching' in v
        assert v[v.index('--max-num-batched-tokens')+1]=='8192'
        assert v[v.index('--tensor-parallel-size')+1]=='2'
        assert v[v.index('--dtype')+1]=='bfloat16'
        if common is None:
            common=v
        assert common==v
        pending=None
        for line in f.with_suffix('.jsonl').read_text().splitlines():
            r=json.loads(line)
            case,rep,phase=r['case'],r['rep'],r['phase']
            assert r['block']==b and r['arm']==arm and phase in phases and -2<=rep<6
            assert r['input_sha']==hashes[case] and r['lengths']==cases[case]
            assert len(r['ttft'])==len(r['tokens'])==len(cases[case])
            assert min(r['ttft'])>0 and all(len(t)==8 for t in r['tokens'])
            assert end<=r['start']<r['end']
            end=r['end']
            if phase=='cold':
                assert pending is None and r['resident_before']<=128
                pending=r
            else:
                assert pending is not None and all(r[k]==pending[k] for k in ('rep','case','rejected','attempt'))
                assert r['rejected']==(r['noise'] or pending['noise'])
                pending=None
            if r['rejected']:
                reject+=1
                continue
            k=(arm,case,phase,b,rep)
            assert k not in seen
            seen[k]=r
            if rep>=0:
                samples.append(dict(arm=arm,case=case,phase=phase,block=b,rep=rep,
                    ttft_ms=med(r['ttft']),requests=len(r['ttft']),elapsed_s=r['end']-r['start'],
                    cpu_s=r['cpu_s'],rss_gib=r['rss']/2**30,
                    gpu4_mib=r['gpu_mib'][0],gpu5_mib=r['gpu_mib'][1],
                    proc_read_mib=r['proc_read']/2**20,device_read_mib=r['read']/2**20,
                    device_write_mib=r['write']/2**20,pre_pages=r['resident_before']))
        assert pending is None
assert len(seen)==4*9*2*3*8
save('batches.csv',samples)
summary=[]
pairs=[]
metrics=[]
for phase in phases:
    for case,ns in cases.items():
        data={a:[seen[a,case,phase,b,i] for b in range(1,4) for i in range(6)] for a in modes}
        for a,rows in data.items():
            times=sorted(t for r in rows for t in r['ttft'])
            metrics.append(dict(phase=phase,case=case,arm=a,requests=len(times),
                batch_ttft_ms=med([med(r['ttft']) for r in rows]),
                request_p50_ms=med(times),request_p95_ms=times[math.ceil(.95*len(times))-1],
                input_tok_s=sum(ns)*len(rows)/sum(r['end']-r['start'] for r in rows),
                cpu_s=med([r['cpu_s'] for r in rows]),rss_gib=med([r['rss'] for r in rows])/2**30,
                max_sampled_gpu_mib=max(max(r['gpu_mib']) for r in rows),
                proc_read_mib=med([r['proc_read'] for r in rows])/2**20,
                disk_read_mib=med([r['read'] for r in rows])/2**20))
        for ref in ('main','pr','async'):
            trial=[]
            for x,y in zip(data[ref],data['packed']):
                ta,tb=med(x['ttft']),med(y['ttft'])
                rows=list(zip(x['tokens'],y['tokens']))
                trial.append(dict(phase=phase,case=case,ref=ref,block=x['block'],rep=x['rep'],
                      ref_ms=ta,packed_ms=tb,saved_pct=100*(1-tb/ta),gap_s=y['start']-x['start'],
                      first=sum(a[0]==b[0] for a,b in rows),exact=sum(a==b for a,b in rows)))
            pairs+=trial
            rates=[x['saved_pct'] for x in trial]
            lo,hi=interval(rates)
            summary.append(dict(phase=phase,case=case,ref=ref,ref_ms=med(x['ref_ms'] for x in trial),
                packed_ms=med(x['packed_ms'] for x in trial),pct=med(rates),lo=lo,hi=hi,
                wins=sum(s>0 for s in rates),pairs=len(rates),block1=med(rates[:6]),
                block2=med(rates[6:12]),block3=med(rates[12:]),
                first=sum(x['first'] for x in trial),exact=sum(x['exact'] for x in trial),
                requests=18*len(ns),abs_gap_s=med(abs(x['gap_s']) for x in trial)))
save('metrics.csv',metrics)
save('pairs.csv',pairs)
save('summary.csv',summary)
print(len(samples),'formal batches',sum(r['requests'] for r in samples),'requests',reject,'excluded batches including warmups')
for r in summary:
    if r['case'] in ('32k','128k'):
        print(r['phase'],r['case'],r['ref'],round(r['pct'],2),r['wins'])
