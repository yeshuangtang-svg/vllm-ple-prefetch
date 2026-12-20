import json,threading,time
def verify(s,cases):
    with (s.T/'serial.jsonl').open('x') as f:
        for tag,j in cases.items():
            ids,h,_=s.fixed(j)
            for i,t in enumerate(ids):
                row=s.send(t,j['new'],threading.Barrier(1),0,time.perf_counter())
                print(json.dumps(dict(tag=tag,i=i,n=len(t),new=j['new'],input=s.sha(t),digest=row['digest'],output=row['output'])),file=f,flush=True)
    print('SERIAL_COMPLETE',s.arm,flush=True)
