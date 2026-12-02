"""Isolated test of SCCP service transport; no operator connections or subscriber data."""
import csv, hashlib, hmac, json, os, queue, secrets, struct, subprocess, threading, time
from pathlib import Path
from statistics import median

OUT=Path("results/interoperability")
OUT.mkdir(parents=True,exist_ok=True)
KEY=secrets.token_bytes(32) # ephemeral laboratory pair key
HDR=struct.Struct("!BHHIIQ") # version/type, IDs, cycle, unix time, nonce: 21 bytes
rows=[]
checks={}
agents=[]

class Agent:
    def __init__(self,pc,kie=True):
        self.pc=pc
        self.q=queue.Queue()
        self.pending=[]
        self.log=open(OUT/f"agent-{pc}.log","w")
        self.p=subprocess.Popen(["./interoperability/sccp_agent",str(pc),str(int(kie))],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        agents.append(self)
        def read():
            for line in self.p.stdout:
                self.q.put(line.strip())
        threading.Thread(target=read,daemon=True).start()
        assert self.q.get(timeout=10)=="READY"
    def send(self,dest,src,dst,data):
        self.p.stdin.write(f"{dest} {src} {dst} {data.hex()}\n")
        self.p.stdin.flush()
    def recv(self,src,dst,timeout=2):
        end=time.monotonic()+timeout
        while True:
            for j,item in enumerate(self.pending):
                if item[:2]==(src,dst):
                    return self.pending.pop(j)[2]
            left=end-time.monotonic()
            if left<=0: raise TimeoutError(f"PC {self.pc} expected {src}/{dst}")
            try: line=self.q.get(timeout=left)
            except queue.Empty: raise TimeoutError(f"PC {self.pc} expected {src}/{dst}")
            if line.startswith("TXERR"): raise RuntimeError(line)
            if line.startswith("RX "):
                _,pc,ssn,target,data=line.split()
                self.pending.append((int(pc),int(target),bytes.fromhex(data)))
    def close(self):
        self.p.terminate()
        try: self.p.wait(timeout=3)
        except subprocess.TimeoutExpired: self.p.kill();self.p.wait()
        self.log.close()

def build(kind,cycle,nonce,report=b"",stamp=None):
    header=HDR.pack(0x10|kind,1,2,cycle,int(time.time()) if stamp is None else stamp,nonce)
    return header+hmac.digest(KEY,header+hashlib.sha256(report).digest(),"sha256")+report

def parse(data,kind,cycle=None,nonce=None,last=None):
    if len(data)<HDR.size+32: return "format"
    header=data[:HDR.size]
    tag=data[HDR.size:HDR.size+32]
    report=data[HDR.size+32:]
    if not hmac.compare_digest(tag,hmac.digest(KEY,header+hashlib.sha256(report).digest(),"sha256")):
        return "hmac"
    typ,m,s,n,t,k=HDR.unpack(header)
    if typ!=0x10|kind or (m,s)!=(1,2): return "identity"
    if abs(int(time.time())-t)>10: return "stale"
    if last is not None and n<=last: return "replay"
    if cycle is not None and n!=cycle: return "cycle"
    if nonce is not None and k!=nonce: return "nonce"
    if kind==1 and report: return "format"
    return "ok"

def record(phase,service,seq,size,start,ok):
    rows.append(dict(phase=phase,service=service,sequence=seq,bytes=size,
                     rtt_ms=(time.monotonic()-start)*1000,success=int(ok)))

def echo(master,peer,seq,phase):
    data=b"LAB-ECHO"+struct.pack("!I",seq)+bytes(range(24))
    start=time.monotonic()
    master.send(peer.pc,201,201,data)
    got=peer.recv(master.pc,201)
    assert got==data
    peer.send(master.pc,201,201,got)
    assert master.recv(peer.pc,201)==data
    record(phase,"synthetic_sccp_echo",seq,len(data),start,True)

def main():
    a,b,c=Agent(1),Agent(2),Agent(3,False)
    # Verify live association readiness by actual payload round trip; no synthetic fallback.
    for attempt in range(10):
        try:
            echo(a,b,10000+attempt,"warmup")
            echo(a,c,20000+attempt,"warmup")
            break
        except TimeoutError:
            time.sleep(1)
    else: raise RuntimeError("no live SCCP echo")
    # Identical SCCP traffic count and payload format, alternated A/B blocks.
    last=0
    for block in range(6):
        phase="baseline" if block%2==0 else "coexistence"
        for seq in range(20):
            serial=block*20+seq
            data=b"LAB-ECHO"+struct.pack("!I",serial)+bytes(range(24))
            start=time.monotonic()
            a.send(2,201,201,data)
            is_kie=phase=="coexistence" and seq%5==0
            if is_kie:
                cycle=last+1
                nonce=secrets.randbits(64)
                req=build(1,cycle,nonce)
                kstart=time.monotonic()
                a.send(2,200,200,req)
            # Both services have been submitted before receiving either.
            got=b.recv(1,201)
            assert got==data
            b.send(1,201,201,got)
            if is_kie:
                got=b.recv(1,200)
                assert got==req and parse(got,1,last=last)=="ok"
                last=cycle
                size=[53,140,200,240][seq//5]
                report=bytes((j%256 for j in range(size-53)))
                resp=build(2,cycle,nonce,report)
                b.send(1,200,200,resp)
            assert a.recv(2,201)==data
            record(phase,"synthetic_sccp_echo",serial,len(data),start,True)
            if is_kie:
                got=a.recv(2,200)
                assert got==resp and parse(got,2,cycle,nonce)=="ok"
                record(phase,"kie",cycle,len(got),kstart,True)
            time.sleep(.025)
    checks["byte_exact_kie_and_echo"]=True
    checks["response_sizes_53_140_200_240"]=True
    # Deliberately invalid control units, transmitted only on local laboratory link.
    cycle=last+1
    nonce=secrets.randbits(64)
    good=build(1,cycle,nonce)
    cases=[("bad_hmac",good[:25]+bytes([good[25]^1])+good[26:],"hmac"),
           ("stale",build(1,cycle,nonce,stamp=int(time.time())-60),"stale"),
           ("replay",build(1,last,nonce),"replay")]
    for name,data,reason in cases:
        a.send(2,200,200,data)
        got=b.recv(1,200)
        assert got==data and parse(got,1,last=last)==reason
        # The application deliberately does not respond.
        try:
            a.recv(2,200,timeout=.25)
            raise AssertionError("unexpected reply")
        except TimeoutError: pass
        checks[name]=True
    # A live node without the private subsystem must still support its existing test service.
    a.send(3,200,200,build(1,cycle,nonce))
    try:
        c.recv(1,200,timeout=.5)
        raise AssertionError("unbound SSN delivered to application")
    except TimeoutError: pass
    echo(a,c,30000,"legacy_after_unknown_ssn")
    checks["unbound_ssn_existing_service_survives"]=True
    checks["response_nonce_mismatch_rejected"]=parse(build(2,cycle,nonce),2,cycle,nonce^1)=="nonce"
    assert all(checks.values())

def summarize():
    with (OUT/"transactions.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=["phase","service","sequence","bytes","rtt_ms","success"])
        writer.writeheader();writer.writerows(rows)
    metrics={}
    for phase,service in sorted({(x["phase"],x["service"]) for x in rows}):
        rr=[x for x in rows if x["phase"]==phase and x["service"]==service]
        times=sorted(x["rtt_ms"] for x in rr)
        metrics[phase+"/"+service]={"completed":len(rr),"median_ms":median(times),
              "p95_ms":times[max(0,(95*len(times)+99)//100-1)],"max_ms":max(times)}
    (OUT/"metrics.json").write_text(json.dumps({"checks":checks,"metrics":metrics},indent=2))
    print(json.dumps({"checks":checks,"metrics":metrics},indent=2),flush=True)

try:
    main()
finally:
    summarize()
    for agent in agents: agent.close()
