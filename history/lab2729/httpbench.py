"""Loopback HTTP streaming load test for a single resident vLLM engine.
Not an OpenAI-compatible public endpoint. Accept only this trial's frozen inputs.
"""
import hashlib,json,threading,time,statistics,queue,random,socket
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from http.client import HTTPConnection

now=time.perf_counter

class Server(ThreadingHTTPServer):
    request_queue_size=64
    daemon_threads=True

def arrivals(j):
    b=j['batch'];rng=random.Random(j['seed']+19)
    if j['arrival']=='burst':return [0.]*b
    if j['arrival']=='waves':return [0. if i<b//2 else .090 for i in range(b)]
    if j['arrival']=='paced':return [.045*i for i in range(b)]
    t=[0.]
    for _ in range(1,b):t.append(t[-1]+rng.expovariate(1/.035))
    return t

def trial(j,ts,eng,rpc,sp,mode,policy):
    b=len(ts);new=j['new'];pending=queue.Queue()
    reply=[queue.Queue() for _ in ts];seen=set();mu=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            self.connection.settimeout(180)
            length=int(self.headers.get('Content-Length',0))
            if length<=0 or length>256000 or self.path!='/bench':
                return self.send_error(400)
            packet=json.loads(self.rfile.read(length))
            i=packet['index']
            with mu:
                if not isinstance(i,int) or not 0<=i<b or packet['ids']!=ts[i] or i in seen:
                    return self.send_error(400)
                seen.add(i)
            self.connection.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            self.send_response(200)
            self.send_header("Content-Type","application/x-ndjson")
            self.send_header("Connection","close")
            self.end_headers()
            pending.put((i,packet['ids'],now()))
            while True:
                msg=reply[i].get(timeout=180)
                if msg is None:break
                self.wfile.write((str(msg)+'\n').encode())
                self.wfile.flush()
    http=Server(('127.0.0.1',0),Handler)
    service=threading.Thread(target=http.serve_forever,args=(.005,),daemon=True)
    service.start()
    delays=arrivals(j)
    barrier=threading.Barrier(b+1,timeout=15)
    def client(i):
        body=json.dumps({'index':i,'ids':ts[i]}).encode()
        con=HTTPConnection('127.0.0.1',http.server_port,timeout=180)
        try:
            barrier.wait()
            time.sleep(max(0,epoch+delays[i]-now()))
            sent=now()
            con.request('POST','/bench',body=body,headers={'Content-Type':'application/json'})
            res=con.getresponse()
            assert res.status==200
            stamps=[];seq=[]
            for _ in range(new):
                line=res.readline()
                if not line:raise ConnectionError('short stream')
                stamps.append(now());seq.append(int(line))
            return sent,stamps,seq
        finally:con.close()
    pool=ThreadPoolExecutor(b)
    clients=[pool.submit(client,i) for i in range(b)]
    epoch=now()+.035
    launched=0
    t=[[] for _ in ts];groups=[];admit=[None]*b;received=[None]*b
    choice=mode;steps=0
    try:
        barrier.wait()
        while launched<b or eng.has_unfinished_requests():
            wave=[]
            if launched<b:
                if not eng.has_unfinished_requests():
                    wave.append(pending.get(timeout=10))
                    # Same 4ms coalescing window for idle arrivals of all arms.
                    close=now()+.004
                    while launched+len(wave)<b and now()<close:
                        try:wave.append(pending.get(timeout=max(0,close-now())))
                        except queue.Empty:break
                while True:
                    try:wave.append(pending.get_nowait())
                    except queue.Empty:break
            if wave:
                wave.sort(key=lambda x:x[0])
                cohort=[]
                for k,inp,at in wave:
                    received[k]=at
                    admit[k]=now()
                    eng.add_request(str(k),{'prompt_token_ids':inp},sp)
                    cohort.append(inp)
                launched+=len(wave)
                groups.append((steps,[w[0] for w in wave]))
                if choice=='auto':choice=policy(cohort,j['budget'],j['chunk'])
                if choice in ('stripe','ahead'):rpc('admit',(choice,cohort))
            for x in eng.step():
                i=int(x.request_id)
                if not x.outputs:continue
                seq=list(x.outputs[0].token_ids)
                assert seq[:len(t[i])]==t[i]
                for v in seq[len(t[i]):]:reply[i].put(v)
                t[i]=seq
                if x.finished:reply[i].put(None)
            steps+=1
            assert steps<2048
        raw=[f.result(timeout=15) for f in clients]
        assert all(seq==t[i] and len(seq)==new for i,(_,_,seq) in enumerate(raw))
        start=min(x[0] for x in raw)
        first=[1000*(a[0]-s) for s,a,_ in raw]
        itl=[1000*(y-x) for _,a,_ in raw for x,y in zip(a,a[1:])]
        span=max(a[-1] for _,a,_ in raw)-start
        return dict(ms=1000*span,ttft=statistics.median(first),ttfts=first,choice=choice,
            digest=hashlib.sha256(json.dumps(t).encode()).hexdigest(),groups=groups,
            itl_ms=itl,tpot_ms=[1000*(a[-1]-a[0])/(new-1) for _,a,_ in raw],
            complete_ms=[1000*(a[-1]-s) for s,a,_ in raw],rate=new*b/span,
            arrival_ms=[1000*d for d in delays],actual_ms=[1000*(s-start) for s,_,_ in raw],
            queue_ms=[1000*(x-y) for x,y in zip(admit,received)])
    finally:
        for q in reply:q.put(None)
        pool.shutdown(wait=True,cancel_futures=True)
        http.shutdown();http.server_close();service.join(2)
