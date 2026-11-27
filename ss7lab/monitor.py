"""KIE: research-layer poll/report over the same simulated FIFO links."""
import struct,hmac,hashlib,math
from collections import Counter
import numpy as np
from .network import OPS,DT

def schema(topo,n):
    return tuple((d,p,o) for d in ("in","out") for p in sorted(topo.adj[n]) for o in OPS)+tuple((d,o) for d in ("origin","term","relay","begin","complete","timeout") for o in OPS)+(("drop",),)

def key(seed,n):return hashlib.sha256(f"synthetic:{seed}:{n}".encode()).digest()

def encode(topo,n,epoch,c,k):
    keys=schema(topo,n)
    values=[int(c[x]) for x in keys]
    assert all(0<=v<2**32 for v in values)
    p=struct.pack("!II"+"I"*len(keys),n,epoch,*values)
    return p+hmac.digest(k,p,"sha256")

def decode(topo,n,epoch,p,k):
    if len(p)!=8+4*len(schema(topo,n))+32:return None
    if not hmac.compare_digest(p[-32:],hmac.digest(k,p[:-32],"sha256")):return None
    a,b,*v=struct.unpack("!II"+"I"*len(schema(topo,n)),p[:-32])
    if (a,b)!=(n,epoch):return None
    return Counter(dict(zip(schema(topo,n),v)))

def wire(size):
    # Explicit segmentation overhead, approximate not MTP2 bit encoding.
    return size+12*math.ceil(size/240)

class Hierarchy:
    def __init__(self,eng,seed):
        self.e=eng;self.seed=seed;self.last={};self.fresh={};self.local={}
        self.rtt={};self.issued=0;self.received=0;self.management_bytes=0
        self.keys={n:key(seed,n) for n in eng.topo.monitored}
        self.masters={m:{} for m in eng.topo.masters}
    def poll(self,epoch,claimed):
        self.fresh={};self.rtt={};self.local=claimed
        for n in self.e.topo.monitored:
            m=self.e.topo.owner[n];self.issued+=1
            self.e.at(self.e.now+.002*n,self._request,n,m,epoch,claimed[n])
    def _request(self,n,m,epoch,c):
        e=self.e;t=e.now
        payload=encode(e.topo,n,epoch,c,self.keys[n])
        def request_done(ok):
            if not ok:return
            def response_done(ok):
                if not ok:return
                decoded=decode(e.topo,n,epoch,payload,self.keys[n])
                if decoded is None:return
                # Zone master receives only authenticated report, then forwards
                # on separately provisioned management plane (fixed latency).
                self.masters[m][n]=(epoch,decoded)
                self.management_bytes+=len(payload)+24
                def coordinator():
                    if e.now >= (epoch+2)*DT:return
                    self.fresh[n]=decoded;self.last[n]=(epoch,decoded)
                    self.rtt[n]=e.now-t;self.received+=1
                e.at(e.now+.005,coordinator)
            e.at(e.now+.001,e.send,n,m,"kie",1,wire(len(payload)),response_done,"kie",epoch+n)
        e.send(m,n,"kie",1,wire(50),request_done,"kie",epoch+n)

def features(c):
    ins=sum(v for k,v in c.items() if k[0]=="in")
    outs=sum(v for k,v in c.items() if k[0]=="out")
    d={"log_in":math.log1p(ins),"log_out":math.log1p(outs),
       "imbalance":(outs-ins)/max(ins+outs,1),"drop":math.log1p(c[("drop",)])}
    for op in OPS:
        for direction in ("in","out"):
            v=sum(v for k,v in c.items() if k[0]==direction and k[-1]==op)
            d[direction+"_"+op]=math.log1p(v)
            d["share_"+direction+"_"+op]=v/max(ins if direction=="in" else outs,1)
        for k in ("begin","complete","timeout","origin","term","relay"):
            d[k+"_"+op]=math.log1p(c[k,op])
    return d

def residual(a,b):
    return abs(a-b)/max(a+b,1)

def observe(h,epoch,include_tap=True):
    topo=h.e.topo;out=[]
    for n in topo.monitored:
        row={"nid":n,"role":topo.nodes[n].role}
        row.update({"local_"+k:v for k,v in features(h.local[n]).items()})
        stamp,c=h.last.get(n,(-1,Counter()))
        row["kie_age"]=epoch-stamp if stamp>=0 else np.nan
        row["kie_received"]=int(n in h.fresh);row["kie_rtt"]=h.rtt.get(n,np.nan)
        row.update({"reported_"+k:v if stamp>=0 else np.nan for k,v in features(c).items()})
        for op in OPS:
            diffs=[];taps=[]
            for p in topo.adj[n]:
                for d,opp in (("in","out"),("out","in")):
                    if n not in h.fresh:continue
                    a=c[d,p,op]
                    if p in h.fresh:
                        b=h.fresh[p][opp,n,op];diffs.append(residual(a,b))
                    if include_tap:
                        b=h.e.tap[epoch,n][d,p,op];taps.append(residual(a,b))
            row["peer_"+op]=max(diffs,default=np.nan)
            row["peer_support_"+op]=len(diffs)
            row["tap_"+op]=max(taps,default=np.nan)
        peers=[features(h.fresh[p])["log_in"] for p in h.fresh if p!=n and topo.nodes[p].zone==topo.nodes[n].zone and topo.nodes[p].role==topo.nodes[n].role]
        row["zone_in"]=features(c)["log_in"]-np.median(peers) if peers and n in h.fresh else np.nan
        out.append(row)
    return out
