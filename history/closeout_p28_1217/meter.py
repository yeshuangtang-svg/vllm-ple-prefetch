import time,threading,contextlib,functools,collections,json
events=collections.deque()
seq=0
step=0
clock=time.perf_counter_ns
cpu=time.thread_time_ns
@contextlib.contextmanager
def span28(label):
    ident=seq
    if ident<16 or ident&4:
        yield
        return
    lane='fg' if threading.current_thread() is threading.main_thread() else 'bg'
    index=step
    t=clock();c=cpu()
    try:yield
    finally:events.append((ident,index,lane,label,t,clock(),cpu()-c))
def timed28(label):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapped(*a,**kw):
            with span28(label):return fn(*a,**kw)
        return wrapped
    return decorator
def flush(path):
    if events:
        with path.open('a') as f:
            while events:f.write(json.dumps(events.popleft())+'\n')
