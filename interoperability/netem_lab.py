"""Paired transport degradation experiment on an isolated loopback SIGTRAN stack."""
import argparse, csv, hashlib, hmac, json, os, queue, random, secrets, struct, subprocess, threading, time
from pathlib import Path
from statistics import median

args=argparse.ArgumentParser()
args.add_argument("--replicate",type=int,required=True)
args=args.parse_args()
OUT=Path("results/interoperability")
OUT.mkdir(parents=True,exist_ok=True)
KEY=secrets.token_bytes(32)
HDR=struct.Struct("!BHHIIQ")
DURATION=15
RATE=150
KIE_RATE=20
DRAIN=6
SCENARIOS={
    "clean": ["delay","0ms"],
    "delay10": ["delay","10ms"],
    "delay40": ["delay","40ms"],
    "jitter20": ["delay","20ms","5ms","distribution","normal"],
    "loss05": ["loss","0.5%"],
    "loss2": ["loss","2%"],
}
rejections=[]
def tc(*args):
    return subprocess.check_output(["tc",*args],text=True)
def netem(name):
    tc("qdisc","replace","dev","lo","root","netem","limit","20000",*SCENARIOS[name])
    return json.loads(tc("-j","-s","qdisc","show","dev","lo"))
def snapshot():
    return json.loads(tc("-j","-s","qdisc","show","dev","lo"))

rows=[]
errors=[]
lock=threading.Lock()
pending={}
agents=[]
last_cycle=0
next_id=0
stop=threading.Event()

def unit(kind,cycle,nonce,report=b""):
    hdr=HDR.pack(0x10|kind,1,2,cycle,int(time.time()),nonce)
    return hdr+hmac.digest(KEY,hdr+hashlib.sha256(report).digest(),"sha256")+report

def decode(raw,kind):
    if len(raw)<53: raise ValueError("short KIE")
    hdr,tag,report=raw[:21],raw[21:53],raw[53:]
    if not hmac.compare_digest(tag,hmac.digest(KEY,hdr+hashlib.sha256(report).digest(),"sha256")):
        raise ValueError("HMAC")
    typ,m,s,n,t,k=HDR.unpack(hdr)
    if typ!=(0x10|kind) or (m,s)!=(1,2): raise ValueError("identity")
    if abs(int(time.time())-t)>10: raise ValueError("freshness")
    return n,k,report

class Agent:
    def __init__(self,pc):
        self.pc=pc
        self.log=open(OUT/f"agent-{pc}.log","w")
        self.p=subprocess.Popen(["./interoperability/sccp_agent",str(pc),"1"],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        agents.append(self)
        self.ready=threading.Event()
        self.thread=threading.Thread(target=self.read,daemon=True)
        self.thread.start()
        if not self.ready.wait(12): raise RuntimeError(f"agent {pc} not ready")
    def send(self,dest,ssn,data):
        self.p.stdin.write(f"{dest} {ssn} {ssn} {data.hex()}\n")
        self.p.stdin.flush()
    def read(self):
        global last_cycle
        try:
            for line in self.p.stdout:
                line=line.strip()
                if line=="READY":
                    self.ready.set()
                    continue
                if line.startswith("TXERR"):
                    with lock: errors.append({"pc":self.pc,"error":line})
                    continue
                if not line.startswith("RX "): continue
                _,src,ssn,dst,hexdata=line.split()
                src,ssn,dst=int(src),int(ssn),int(dst)
                if src!=3-self.pc or ssn!=dst or dst not in (200,201):
                    raise ValueError("unexpected address")
                raw=bytes.fromhex(hexdata)
                if dst==201:
                    if len(raw)!=36 or raw[:8]!=b"LAB-ECHO": raise ValueError("echo format")
                    ident=struct.unpack("!I",raw[8:12])[0]
                    if self.pc==2:
                        self.send(1,201,raw)
                        continue
                    service="echo"
                else:
                    try:
                        ident,nonce,report=decode(raw,1 if self.pc==2 else 2)
                    except ValueError as exc:
                        if str(exc)=="freshness":
                            with lock: rejections.append({"pc":self.pc,"reason":"freshness","at_ns":time.monotonic_ns()})
                            continue
                        raise
                    if self.pc==2:
                        if report: raise ValueError("unexpected report")
                        if ident<=last_cycle:
                            with lock: rejections.append({"pc":self.pc,"reason":"cycle","id":ident,"at_ns":time.monotonic_ns()})
                            continue
                        last_cycle=ident
                        size=(53,140,200,240)[ident%4]
                        self.send(1,200,unit(2,ident,nonce,bytes(j%256 for j in range(size-53))))
                        continue
                    service="kie"
                now=time.monotonic_ns()
                with lock:
                    entry=pending.get((service,ident))
                    if entry is None:
                        errors.append({"pc":self.pc,"error":"unsolicited response","id":ident})
                        continue
                    if entry["received_ns"]:
                        errors.append({"pc":self.pc,"error":"duplicate response","id":ident})
                        continue
                    if service=="echo":
                        if raw!=entry["_payload"]: raise ValueError("echo payload differs")
                    else:
                        size=(53,140,200,240)[ident%4]
                        if nonce!=entry["_nonce"] or len(raw)!=size or report!=bytes(j%256 for j in range(size-53)):
                            raise ValueError("KIE response payload differs")
                    entry["received_ns"]=now
        except Exception as exc:
            with lock: errors.append({"pc":self.pc,"error":repr(exc)})
        finally:
            if not stop.is_set():
                with lock: errors.append({"pc":self.pc,"error":"reader terminated unexpectedly"})
    def close(self):
        self.p.terminate()
        try: self.p.wait(timeout=3)
        except subprocess.TimeoutExpired: self.p.kill();self.p.wait()
        self.thread.join(timeout=2)
        self.log.close()

def cpu_ticks(pid):
    try:
        # /proc stat after final ')' starts at field 3.
        fields=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
        return int(fields[11])+int(fields[12])
    except (OSError,ValueError,IndexError): return None

def rss_kib(pid):
    try:
        return int(next(l for l in Path(f"/proc/{pid}/status").read_text().splitlines() if l.startswith("VmRSS:")).split()[1])
    except (OSError,ValueError,StopIteration): return None

def phase(a,b,scenario,order):
    global next_id
    rate,mode=RATE,"coexistence"
    config=netem(scenario)
    time.sleep(1)
    before=snapshot()
    plan=[(j/rate,"echo") for j in range(rate*DURATION)]
    if mode=="coexistence":
        plan.extend(((j+.5)/KIE_RATE,"kie") for j in range(KIE_RATE*DURATION))
    plan.sort()
    pids={"agent1":a.p.pid,"agent2":b.p.pid,"controller":os.getpid(),"stp":int(os.environ["STP_PID"])}
    cpu0={k:cpu_ticks(v) for k,v in pids.items()}
    t0=time.monotonic_ns()
    wall0=time.time_ns()
    phase_rows=[]
    for offset,service in plan:
        target=t0+int(offset*1e9)
        remaining=(target-time.monotonic_ns())/1e9
        if remaining>0: time.sleep(remaining)
        next_id+=1
        ident=next_id
        nonce=secrets.randbits(64)
        raw=(b"LAB-ECHO"+struct.pack("!I",ident)+bytes(range(24))) if service=="echo" else unit(1,ident,nonce)
        entry=dict(replicate=args.replicate,scenario=scenario,rate=rate,mode=mode,order=order,service=service,
                   id=ident,scheduled_ns=target,sent_ns=0,received_ns=0,
                   request_bytes=len(raw),response_bytes=len(raw) if service=="echo" else (53,140,200,240)[ident%4],
                   _payload=raw,_nonce=nonce)
        with lock:
            pending[(service,ident)]=entry
            rows.append(entry)
            phase_rows.append(entry)
            entry["sent_ns"]=time.monotonic_ns()
        try: a.send(2,201 if service=="echo" else 200,raw)
        except Exception as exc:
            with lock: errors.append({"id":ident,"error":repr(exc)})
            raise
    elapsed=(time.monotonic_ns()-t0)/1e9
    # Fixed application deadline of 2 seconds per transaction; drain for late responses.
    time.sleep(DRAIN)
    cpu1={k:cpu_ticks(v) for k,v in pids.items()}
    wall1=time.time_ns()
    result={"scenario":scenario,"netem_args":SCENARIOS[scenario],"qdisc_config":config,"qdisc_before":before,"qdisc_after":snapshot(),"rate":rate,"mode":mode,"order":order,"scheduled_seconds":DURATION,
            "send_elapsed_seconds":elapsed,"wall_start_ns":wall0,"wall_end_ns":wall1,
            "cpu_seconds_including_drain":{k:(cpu1[k]-cpu0[k])/os.sysconf("SC_CLK_TCK") if cpu1[k] is not None and cpu0[k] is not None else None for k in pids},
            "rss_kib_end":{k:rss_kib(v) for k,v in pids.items()}}
    for service in ("echo","kie"):
        rr=[v for v in phase_rows if v["service"]==service]
        if not rr: continue
        rtts=sorted((v["received_ns"]-v["sent_ns"])/1e6 for v in rr if v["received_ns"] and v["received_ns"]-v["sent_ns"]<=2e9)
        lag=sorted((v["sent_ns"]-v["scheduled_ns"])/1e6 for v in rr)
        def quant(a,p): return a[max(0,(p*len(a)+99)//100-1)] if a else None
        result[service]={"attempted":len(rr),"on_time":len(rtts),"late_or_missing":len(rr)-len(rtts),
                         "delivery":len(rtts)/len(rr),"median_ms":median(rtts) if rtts else None,
                         "p95_ms":quant(rtts,95),"p99_ms":quant(rtts,99),"max_ms":max(rtts) if rtts else None,
                         "send_lag_p95_ms":quant(lag,95),"send_lag_max_ms":max(lag),
                         "offered_per_second":len(rr)/max(DURATION,elapsed)}
    print(json.dumps(result),flush=True)
    return result

results=[]
try:
    a,b=Agent(1),Agent(2)
    rng=random.Random(args.replicate)
    scenarios=list(SCENARIOS)
    rng.shuffle(scenarios)
    for scenario in scenarios:
        results.append(phase(a,b,scenario,len(results)))
    assert len(rows)==DURATION*(RATE+KIE_RATE)*len(SCENARIOS)
    if errors: raise RuntimeError(f"{len(errors)} protocol/application errors: {errors[:5]}")
finally:
    stop.set()
    for agent in agents: agent.close()
    with (OUT/"netem_transactions.csv").open("w") as f:
        fields=["replicate","scenario","rate","mode","order","service","id","scheduled_ns","sent_ns","received_ns",
                "request_bytes","response_bytes","rtt_ms","on_time"]
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        w.writeheader()
        for row in rows:
            rtt=(row["received_ns"]-row["sent_ns"])/1e6 if row["received_ns"] else None
            w.writerow(dict(row,rtt_ms=rtt,on_time=int(rtt is not None and rtt<=2000)))
    (OUT/"netem_metrics.json").write_text(json.dumps({"replicate":args.replicate,"phases":results,"errors":errors,"rejections":rejections},indent=2))
    print("SUMMARY",json.dumps({"replicate":args.replicate,"phases":len(results),"transactions":len(rows),"errors":len(errors)}),flush=True)
