"""Local SIGTRAN failover pilot with a per-subordinate authenticated lease.

Three real SCCP/M3UA client processes, one unmodified STP. The test controller
hosts the endpoint application state machines, not a distributed election.
Only the subordinate decides which authenticated master owns its lease.
The standby probes continuously, regardless of fault injection.
"""
import argparse,csv,hashlib,hmac,json,queue,random,secrets,struct,subprocess,threading,time
from pathlib import Path
from statistics import median
from map_fixture import begin,end,validate,self_test

p=argparse.ArgumentParser()
p.add_argument("--replicate",type=int,required=True)
p.add_argument("--scenario",choices=("control","crash_restart"),required=True)
p.add_argument("--out",required=True)
args=p.parse_args()
OUT=Path(args.out);OUT.mkdir(parents=True,exist_ok=True)
POLL=.2
LEASE=1.0
DURATION=18.0
MAP_RATE=50
KEY={1:secrets.token_bytes(32),3:secrets.token_bytes(32)}
HDR=struct.Struct("!BHHIIQ")
ROLE=struct.Struct("!HI")
events=[]
errors=[]
rows=[]
pending={}
inbox=queue.Queue()
all_agents=[]
agents={}
seq={1:0,3:0}
last={1:0,3:0}
owner=1
epoch=1
expires=0.0
role_since=0.0
fault_at=None
restart_at=None
restart_ready=None
first_backup=None
initial_primary=None
last_primary=None
old_primary_denied=0
before_fault_denials=0
started=0.0

def log(kind,**kw):
    events.append(dict(event=kind,elapsed_s=time.monotonic()-started,**kw))

def pack(kind,master,n,nonce,report=b""):
    hdr=HDR.pack(0x10|kind,master,2,n,int(time.time()),nonce)
    return hdr+hmac.digest(KEY[master],hdr+hashlib.sha256(report).digest(),"sha256")+report

def unpack(raw,master,allowed):
    if len(raw)<53: raise ValueError("short KIE")
    hdr,tag,report=raw[:21],raw[21:53],raw[53:]
    if not hmac.compare_digest(tag,hmac.digest(KEY[master],hdr+hashlib.sha256(report).digest(),"sha256")):
        raise ValueError("HMAC")
    typ,m,s,n,t,k=HDR.unpack(hdr)
    if typ not in [0x10|v for v in allowed] or (m,s)!=(master,2): raise ValueError("identity or type")
    if abs(int(time.time())-t)>10: raise ValueError("freshness")
    return typ&15,n,k,report

class Agent:
    def __init__(self,pc,generation=0):
        self.pc=pc;self.generation=generation;self.expected_stop=False
        self.ready=threading.Event()
        self.log=open(OUT/f"agent-{pc}-{generation}.log","w")
        self.p=subprocess.Popen(["./interoperability/sccp_agent",str(pc),"1"],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        all_agents.append(self)
        self.thread=threading.Thread(target=self.read,daemon=True);self.thread.start()
    def read(self):
        for line in self.p.stdout:
            line=line.strip()
            if line=="READY": self.ready.set()
            else: inbox.put((self,line))
        inbox.put((self,"EOF"))
    def send(self,dest,ssn,raw):
        self.p.stdin.write(f"{dest} {ssn} {ssn} {raw.hex()}\n")
        self.p.stdin.flush()
    def crash(self):
        self.expected_stop=True
        self.p.kill()
        self.p.wait(timeout=2)
    def close(self):
        self.expected_stop=True
        if self.p.poll() is None: self.p.terminate()
        try: self.p.wait(timeout=3)
        except subprocess.TimeoutExpired: self.p.kill();self.p.wait()
        self.thread.join(timeout=2)
        self.log.close()

def issue(master,service,n,raw,nonce=None):
    a=agents[master]
    key=(master,service,n)
    now=time.monotonic()
    row=dict(master=master,service=service,sequence=n,generation=a.generation,
             sent_s=now-started,received_s=None,rtt_ms=None,outcome="missing",epoch=None,owner=None)
    rows.append(row);pending[key]=(row,nonce)
    a.send(2,200 if service=="kie" else 201,raw)

def process(agent,line):
    global owner,epoch,expires,role_since,first_backup,initial_primary,last_primary
    global old_primary_denied,before_fault_denials
    now=time.monotonic()
    pc=agent.pc
    if line=="EOF":
        if not agent.expected_stop: errors.append(f"unexpected EOF PC {pc}")
        return
    if line.startswith("TXERR"):
        # A reply to a just-crashed process can legitimately fail. Do not hide
        # transport errors from the other endpoints or outside the fault window.
        if args.scenario=="crash_restart" and pc==2 and fault_at is not None and 0<=now-fault_at<.2:
            log("fault_window_tx_error",pc=pc,detail=line)
        else: errors.append(f"PC {pc}: {line}")
        return
    if not line.startswith("RX "): return
    _,src,ssn,dst,hexdata=line.split()
    src,ssn,dst=int(src),int(ssn),int(dst);raw=bytes.fromhex(hexdata)
    if ssn!=dst or dst not in (200,201): raise ValueError("SCCP address")
    if dst==201:
        if pc==2 and src==3:
            n=validate(raw)
            agent.send(3,201,end(n))
            return
        if pc!=3 or src!=2: raise ValueError("MAP route")
        n=validate(raw,True);service="map";outcome="report";e=o=None
    elif pc==2:
        if src not in (1,3): raise ValueError("KIE master")
        typ,n,nonce,report=unpack(raw,src,(1,))
        if report or n<=last[src]: raise ValueError("request replay or report")
        last[src]=n
        # First request of the primary initializes the lease. Subsequent
        # changes are authorized solely by local lease expiry, not fault flags.
        if expires and now>=expires and src!=owner:
            old=owner;owner=src;epoch+=1;role_since=now
            log("lease_transfer",old_owner=old,new_owner=owner,epoch=epoch)
        if src==owner:
            expires=now+LEASE
            typ=2;payload=ROLE.pack(owner,epoch)+b"LAB-REPORT"
            log("report_issued",master=src,sequence=n,epoch=epoch)
        else:
            typ=3;payload=ROLE.pack(owner,epoch)
        agent.send(src,200,pack(typ,src,n,nonce,payload))
        return
    else:
        if src!=2 or pc not in (1,3): raise ValueError("KIE response route")
        typ,n,nonce,report=unpack(raw,pc,(2,3))
        if len(report)!=(ROLE.size+10 if typ==2 else ROLE.size):
            raise ValueError("response length")
        o,e=ROLE.unpack(report[:ROLE.size])
        if typ==2 and (o!=pc or report[ROLE.size:]!=b"LAB-REPORT"):
            raise ValueError("incorrect owner/report")
        if typ==3 and o==pc: raise ValueError("denial to owner")
        service="kie";outcome="report" if typ==2 else "denied"
    key=(pc,service,n)
    if key not in pending: raise ValueError("unsolicited response")
    row,expected_nonce=pending[key]
    if row["received_s"] is not None: raise ValueError("duplicate response")
    if service=="kie" and nonce!=expected_nonce: raise ValueError("nonce")
    row.update(received_s=now-started,rtt_ms=(now-started-row["sent_s"])*1000,outcome=outcome,epoch=e,owner=o)
    if service=="kie":
        if pc==1 and outcome=="report":
            if initial_primary is None: initial_primary=now
            last_primary=now
        if pc==3 and outcome=="denied" and fault_at is None: before_fault_denials+=1
        if pc==3 and outcome=="report" and first_backup is None:
            first_backup=now;log("first_backup_report",epoch=e)
        if pc==1 and outcome=="denied" and agent.generation==1:
            old_primary_denied+=1

def drain():
    for _ in range(500):
        try: a,line=inbox.get_nowait()
        except queue.Empty: break
        process(a,line)

def run():
    global started,expires,fault_at,restart_at,restart_ready
    self_test()
    for pc in (1,2,3):
        agents[pc]=Agent(pc)
        if not agents[pc].ready.wait(12): raise RuntimeError(f"PC {pc} not ready")
    started=time.monotonic()
    # Initialize and verify primary lease before any reserve probe.
    seq[1]+=1;nonce=secrets.randbits(64);issue(1,"kie",seq[1],pack(1,1,seq[1],nonce),nonce)
    until=time.monotonic()+2
    while initial_primary is None and time.monotonic()<until:
        drain();time.sleep(.001)
    if initial_primary is None: raise RuntimeError("initial primary report missing")
    t0=time.monotonic()
    fault_offset=random.Random(args.replicate).uniform(5,7)
    due={1:t0+POLL,3:t0+.1}
    # Fixed integer count and absolute deadlines: no accumulated rounding.
    map_seq=0;map_count=int(DURATION*MAP_RATE)
    while time.monotonic()<t0+DURATION or map_seq<map_count:
        drain()
        now=time.monotonic()
        if args.scenario=="crash_restart" and fault_at is None and now>=t0+fault_offset:
            fault_at=now;log("primary_crash")
            agents[1].crash()
        if fault_at is not None and restart_at is None and now>=fault_at+4:
            restart_at=now;log("primary_restart")
            agents[1]=Agent(1,1)
        if restart_at is not None and restart_ready is None and agents[1].ready.is_set():
            restart_ready=now;log("restarted_ASP_active")
        for master in (1,3):
            # Skip polling dead/not-yet-active process. Backup schedule is
            # unaffected by failure and does not consult the fault flag.
            if now>=due[master]:
                due[master]+=POLL
                a=agents[master]
                if a.ready.is_set() and a.p.poll() is None:
                    seq[master]+=1;nonce=secrets.randbits(64)
                    issue(master,"kie",seq[master],pack(1,master,seq[master],nonce),nonce)
        while map_seq<map_count and now>=t0+map_seq/MAP_RATE:
            map_seq+=1;issue(3,"map",map_seq,begin(map_seq))
        time.sleep(.0005)
    until=time.monotonic()+2
    while time.monotonic()<until:
        drain();time.sleep(.002)
    maps=[r for r in rows if r["service"]=="map"]
    transfers=[e for e in events if e["event"]=="lease_transfer"]
    report_events=[e for e in events if e["event"]=="report_issued"]
    invalid_grants=[e for e in report_events if e["master"]!= (1 if e["epoch"]==1 else 3)]
    before=before_fault_denials
    assert len(maps)==int(DURATION*MAP_RATE),len(maps)
    assert all(r["outcome"]=="report" and r["rtt_ms"]<=2000 for r in maps),"MAP incomplete"
    assert before>=10 and not invalid_grants and not errors,(before,invalid_grants,errors)
    if args.scenario=="control":
        assert not transfers and first_backup is None and owner==1
    else:
        assert len(transfers)==1 and transfers[0]["new_owner"]==3 and owner==3
        assert first_backup is not None and fault_at is not None and 0<=first_backup-fault_at<LEASE+POLL+.5
        assert restart_ready is not None and old_primary_denied>=5,old_primary_denied
        assert not any(e["master"]==1 and e["elapsed_s"]>transfers[0]["elapsed_s"] for e in report_events)
    return True

ok=False
try:
    ok=run()
finally:
    for a in all_agents: a.close()
    with (OUT/"transactions.csv").open("w") as f:
        fields=["master","service","sequence","generation","sent_s","received_s","rtt_ms","outcome","epoch","owner"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    (OUT/"events.json").write_text(json.dumps(events,indent=2))
    maps=[r for r in rows if r["service"]=="map"]
    timely=[r["rtt_ms"] for r in maps if r["rtt_ms"] is not None and r["rtt_ms"]<=2000]
    transfers=[e for e in events if e["event"]=="lease_transfer"]
    result=dict(replicate=args.replicate,scenario=args.scenario,passed=ok,errors=errors,
                poll_s=POLL,lease_s=LEASE,map_attempted=len(maps),map_on_time=len(timely),
                map_median_ms=median(timely) if timely else None,
                map_p95_ms=sorted(timely)[(95*len(timely)+99)//100-1] if timely else None,
                primary_reports=sum(r["master"]==1 and r["service"]=="kie" and r["outcome"]=="report" for r in rows),
                reserve_reports=sum(r["master"]==3 and r["service"]=="kie" and r["outcome"]=="report" for r in rows),
                reserve_denials=sum(r["master"]==3 and r["service"]=="kie" and r["outcome"]=="denied" for r in rows),
                before_fault_denials=before_fault_denials,restarted_primary_denials=old_primary_denied,
                transfer_count=len(transfers),final_owner=owner,final_epoch=epoch,
                fault_elapsed_s=fault_at-started if fault_at is not None else None,
                failover_ms=(first_backup-fault_at)*1000 if first_backup is not None and fault_at is not None else None,
                observation_gap_ms=(first_backup-last_primary)*1000 if first_backup is not None and last_primary is not None else None,
                restart_ready_ms=(restart_ready-restart_at)*1000 if restart_ready is not None and restart_at is not None else None)
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2))
    print("FAILOVER_RESULT",json.dumps(result),flush=True)
