# Collect NVML activity off the client request path, without persisting peer IDs.
import threading,os,time,json
def watch(path,pids):
    import pynvml as nv
    nv.nvmlInit()
    devices = [nv.nvmlDeviceGetHandleByIndex(i) for i in (2,3)]
    pgid=os.getpgrp()
    def loop():
        with path.open('x') as f:
            while True:
                row=[time.time()]
                for d in devices:
                    foreign=own=0
                    for p in nv.nvmlDeviceGetComputeRunningProcesses(d):
                        try: mine=p.pid in pids or os.getpgid(p.pid)==pgid
                        except ProcessLookupError:continue
                        except PermissionError:mine=False
                        if mine:own+=p.usedGpuMemory
                        else:foreign+=p.usedGpuMemory
                    row.append([round(own/2**20),round(foreign/2**20),nv.nvmlDeviceGetUtilizationRates(d).gpu,nv.nvmlDeviceGetClockInfo(d,nv.NVML_CLOCK_SM)])
                print(json.dumps(row),file=f,flush=True)
                time.sleep(.25)
    threading.Thread(target=loop,daemon=True).start()
