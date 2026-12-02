"""Isolated test of large KIE reports on unmodified Osmocom SCCP.
UDT payload limit probing and explicitly application-layer authenticated pages.
Not an XUDT implementation. All traffic and data are laboratory-only.
"""
import argparse,csv,hashlib,hmac,json,queue,random,secrets,struct,subprocess,threading,time
from pathlib import Path
from statistics import median
from map_fixture import begin,end,validate,self_test

p=argparse.ArgumentParser()
p.add_argument("--replicate",type=int,required=True)
args=p.parse_args()
OUT=Path("results/interoperability");OUT.mkdir(parents=True,exist_ok=True)
KEY=secrets.token_bytes(32)
HDR=struct.Struct("!BHHIIQ")
META=struct.Struct("!HHI32s")
PAGE=147
MAX_REPORT=4096
MAX_PAGES=(MAX_REPORT+53+PAGE-1)//PAGE
AGENTS=[]
rows=[];checks={};direct=[];errors=[]
cycle=0

class Agent:
    def __init__(self,pc):
        self.pc=pc;self.q=queue.Queue()
        self.log=open(OUT/f"agent-{pc}.log","w")
        self.p=subprocess.Popen(["./interoperability/sccp_agent",str(pc),"1"],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        AGENTS.append(self)
        threading.Thread(target=self.read,daemon=True).start()
        assert self.q.get(timeout=12)=="READY"
    def read(self):
        for line in self.p.stdout: self.q.put(line.strip())
        self.q.put("EOF")
    def send(self,dest,ssn,raw):
        assert len(raw)<=480
        self.p.stdin.write(f"{dest} {ssn} {ssn} {raw.hex()}\n");self.p.stdin.flush()
    def recv(self,src,ssn,timeout=2):
        line=self.q.get(timeout=timeout)
        if not line.startswith("RX "): raise RuntimeError(f"PC {self.pc}: {line}")
        fields=line.split(maxsplit=4)
        assert tuple(map(int,fields[1:4]))==(src,ssn,ssn)
        return bytes.fromhex(fields[4]) if len(fields)==5 else b""
    def close(self):
        self.p.terminate()
        try:self.p.wait(timeout=3)
        except subprocess.TimeoutExpired:self.p.kill();self.p.wait()
        self.log.close()

def build(kind,n,nonce,report=b""):
    head=HDR.pack(0x10|kind,1,2,n,int(time.time()),nonce)
    return head+hmac.digest(KEY,head+hashlib.sha256(report).digest(),"sha256")+report

def parse(raw,kind,n,nonce):
    if len(raw)<53: raise ValueError("short")
    head,tag,report=raw[:21],raw[21:53],raw[53:]
    if not hmac.compare_digest(tag,hmac.digest(KEY,head+hashlib.sha256(report).digest(),"sha256")):
        raise ValueError("hmac")
    typ,m,s,c,t,k=HDR.unpack(head)
    if (typ,m,s,c,k)!=(0x10|kind,1,2,n,nonce): raise ValueError("identity")
    if abs(int(time.time())-t)>10: raise ValueError("freshness")
    return report

def make_pages(n,nonce,whole):
    if not 53<=len(whole)<=MAX_REPORT+53: raise ValueError("size")
    total=(len(whole)+PAGE-1)//PAGE
    digest=hashlib.sha256(whole).digest()
    return [build(3,n,nonce,META.pack(i,total,len(whole),digest)+whole[i*PAGE:(i+1)*PAGE]) for i in range(total)]

class Assembly:
    def __init__(self,n,nonce,ttl=2.0):
        self.n=n;self.nonce=nonce;self.deadline=time.monotonic()+ttl
        self.meta=None;self.pages={};self.done=False
    def add(self,raw):
        if self.done: raise ValueError("completed")
        if time.monotonic()>self.deadline: raise ValueError("expired")
        if len(raw)>240: raise ValueError("page size")
        body=parse(raw,3,self.n,self.nonce)
        if len(body)<META.size: raise ValueError("metadata")
        i,total,length,digest=META.unpack(body[:META.size])
        data=body[META.size:]
        if not 53<=length<=MAX_REPORT+53 or not 1<=total<=MAX_PAGES or total!=(length+PAGE-1)//PAGE or i>=total:
            raise ValueError("bounds")
        if len(data)!=min(PAGE,length-i*PAGE): raise ValueError("chunk length")
        m=(total,length,digest)
        if self.meta is not None and m!=self.meta: raise ValueError("inconsistent metadata")
        self.meta=m
        if i in self.pages and self.pages[i]!=data: raise ValueError("conflicting duplicate")
        self.pages[i]=data
        if len(self.pages)!=total:return None
        whole=b"".join(self.pages[j] for j in range(total))
        if len(whole)!=length or hashlib.sha256(whole).digest()!=digest: raise ValueError("digest")
        report=parse(whole,2,self.n,self.nonce)
        self.done=True
        return report

def start_request(a,b):
    global cycle
    cycle+=1;n=cycle;nonce=secrets.randbits(64)
    req=build(1,n,nonce)
    a.send(2,200,req)
    assert b.recv(1,200)==req and parse(req,1,n,nonce)==b""
    return n,nonce

def echo_map(a,b,ident):
    raw=begin(ident);a.send(2,201,raw)
    assert validate(b.recv(1,201))==ident
    b.send(1,201,end(ident))
    assert validate(a.recv(2,201),True)==ident

def payload(size,n):
    return random.Random((args.replicate<<32)|n).randbytes(size)

def test_pages(a,b,size,trial):
    n,nonce=start_request(a,b);report=payload(size,n);whole=build(2,n,nonce,report)
    pages=make_pages(n,nonce,whole);order=list(range(len(pages)))
    if trial%3==1: random.Random(n).shuffle(order)
    if trial%3==2: order.insert(1,order[0]) # deliberate identical duplicate
    asm=Assembly(n,nonce);start=time.monotonic();result=None
    for j in order:
        assert len(pages[j])<=240
        b.send(1,200,pages[j])
        got=a.recv(2,200);assert got==pages[j]
        received=asm.add(got)
        if received is not None:
            assert result is None
            result=received
    assert result==report
    rows.append(dict(size_bytes=size,trial=trial,pages=len(pages),sent_pages=len(order),
                     wire_user_bytes=sum(len(pages[j]) for j in order),
                     rtt_ms=(time.monotonic()-start)*1000,success=1))
    echo_map(a,b,100000+n)

def rejection(a,b,name,reason,mutate):
    n,nonce=start_request(a,b);whole=build(2,n,nonce,payload(600,n))
    pages=make_pages(n,nonce,whole);asm=Assembly(n,nonce)
    for raw in mutate(n,nonce,pages):
        b.send(1,200,raw)
        got=a.recv(2,200);assert got==raw
        try: result=asm.add(got)
        except ValueError as exc:
            assert str(exc)==reason,(name,str(exc),reason)
            checks[name]=True;return
        assert result is None
    raise AssertionError(f"{name} not rejected")

def main():
    self_test()
    a,b=Agent(1),Agent(2)
    echo_map(a,b,1)
    for size in (53,140,200,240,250,255,256,300,480):
        n,nonce=start_request(a,b);whole=build(2,n,nonce,payload(size-53,n))
        b.send(1,200,whole)
        try:
            got=a.recv(2,200,timeout=.6)
            status="exact" if got==whole else "mismatch"
            received=len(got)
            try: parse(got,2,n,nonce);authenticated=True
            except ValueError: authenticated=False
        except queue.Empty: status="timeout";received=0;authenticated=False
        direct.append(dict(size_bytes=size,status=status,received_bytes=received,authenticated=authenticated))
        print("DIRECT",json.dumps(direct[-1]),flush=True)
        if size<=240: assert status=="exact" and authenticated
        # A local rejection of oversize data is a measured capability limit.
        # Drain only explicit send errors on the sending endpoint, never
        # quietly consume unexpected data indications.
        while True:
            try: line=b.q.get_nowait()
            except queue.Empty:break
            if line.startswith("TXERR") and size>240:
                direct[-1]["send_error"]=line
            else:raise RuntimeError(line)
        echo_map(a,b,200000+n)
    for size in (256,512,1024,2048,4096):
        for trial in range(12): test_pages(a,b,size,trial)
    rejection(a,b,"tampered_page","hmac",lambda n,k,p:[p[0][:-1]+bytes([p[0][-1]^1])])
    rejection(a,b,"wrong_nonce","identity",lambda n,k,p:[make_pages(n,k^1,build(2,n,k^1,b"x"*600))[0]])
    def conflict(n,k,p):
        body=parse(p[0],3,n,k)
        return [p[0],build(3,n,k,body[:-1]+bytes([body[-1]^1]))]
    rejection(a,b,"conflicting_duplicate","conflicting duplicate",conflict)
    def invalid_meta(n,k,p):
        body=parse(p[0],3,n,k)
        i,total,length,d= META.unpack(body[:META.size])
        return [build(3,n,k,META.pack(i,total,MAX_REPORT+54,d)+body[META.size:])]
    rejection(a,b,"oversize_metadata","bounds",invalid_meta)
    n,k=start_request(a,b);pages=make_pages(n,k,build(2,n,k,b"x"*600))
    asm=Assembly(n,k,ttl=.4)
    for raw in pages[:-1]:
        b.send(1,200,raw);assert asm.add(a.recv(2,200)) is None
    time.sleep(.45)
    b.send(1,200,pages[-1])
    try: asm.add(a.recv(2,200));raise AssertionError("expired report accepted")
    except ValueError as exc:assert str(exc)=="expired"
    checks["incomplete_report_timeout"]=True
    # Replayed earlier cycle must not enter a new assembly.
    old=pages[0];n2,k2=start_request(a,b);asm=Assembly(n2,k2)
    b.send(1,200,old)
    try:asm.add(a.recv(2,200));raise AssertionError("old page accepted")
    except ValueError as exc:assert str(exc)=="identity"
    checks["previous_cycle_replay"]=True
    # Validate that a whole-report tag is required even if all page tags verify.
    n,k=start_request(a,b);whole=build(2,n,k,b"x"*600);whole=whole[:-1]+bytes([whole[-1]^1])
    asm=Assembly(n,k)
    for raw in make_pages(n,k,whole):
        b.send(1,200,raw)
        try: assert asm.add(a.recv(2,200)) is None
        except ValueError as exc:assert str(exc)=="hmac";checks["whole_report_integrity"]=True
    echo_map(a,b,300000+n)
    assert len(rows)==60 and len(checks)==7 and all(checks.values())

passed=False
try:
    main();passed=True
finally:
    for a in AGENTS:a.close()
    with (OUT/"page_transactions.csv").open("w") as f:
        fields=["size_bytes","trial","pages","sent_pages","wire_user_bytes","rtt_ms","success"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    metrics={}
    for size in sorted({r["size_bytes"] for r in rows}):
        rr=[r for r in rows if r["size_bytes"]==size];times=sorted(r["rtt_ms"] for r in rr)
        metrics[str(size)]=dict(completed=len(rr),pages=rr[0]["pages"],median_ms=median(times),
                                p95_ms=times[(95*len(times)+99)//100-1],max_ms=max(times),
                                user_bytes_no_duplicate=rr[0]["wire_user_bytes"])
    result=dict(replicate=args.replicate,passed=passed,direct=direct,checks=checks,metrics=metrics,
                completed=len(rows),native_xudt_claimed=False)
    (OUT/"large_kie_metrics.json").write_text(json.dumps(result,indent=2))
    print("LARGE_KIE_RESULT",json.dumps(result),flush=True)
