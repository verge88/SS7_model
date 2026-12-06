"""KIE: research-layer poll/report over the same simulated FIFO links."""
import struct,hmac,hashlib,math
from collections import Counter
import numpy as np
from .network import OPS,DT,stage_count
from .flow_history import HISTORY_FIELDS,history_features

CONTEXT_FIELDS=("pairs","sources","destinations","top_share","entropy","external_share")

def schema(topo,n):
    base=tuple((d,p,o) for d in ("in","out") for p in sorted(topo.adj[n]) for o in OPS)+tuple((d,o) for d in ("origin","term","relay","begin","complete","timeout") for o in OPS)+(("drop",),)
    if getattr(topo,"context_enabled",False):
        base+=tuple(("context",d,op,f) for d in ("in","out") for op in OPS for f in CONTEXT_FIELDS)
    if getattr(topo,"flow_history_enabled",False):
        base+=tuple(("history",d,op,f) for d in ("in","out") for op in OPS for f in HISTORY_FIELDS)
    if getattr(topo,"stage_enabled",False):
        base+=tuple(("stage",d,op,j) for d in ("in","out") for op in OPS for j in range(stage_count(op)))
    if getattr(topo,"processing_telemetry_enabled",False):
        base+=(("proc","messages"),("proc","busy_us"),("proc","queue_us"))
    if getattr(topo,"fault_telemetry_enabled",False):
        base+=(("link_errors",),)
    return base

def measured(c,rng,miss=.006,extra=.003):
    """Independent counter observation, no access to episode labels."""
    return Counter({k:int(rng.binomial(int(v),1-miss)+rng.poisson(extra*int(v)))
                    for k,v in c.items() if v>0})

def summarize_flows(topo,flow):
    """Fixed-size summaries of observed abstract endpoint pairs, no IDs on wire.

    Ratios and Shannon entropy (bits) encoded as integers / 10000.
    The input is the agent's measurement, not simulator truth.
    """
    out=Counter()
    groups={}
    for (d,op,a,b),v in flow.items():
        if v>0:groups.setdefault((d,op),Counter())[a,b]+=v
    for (d,op),c in groups.items():
        total=sum(c.values());p=np.array(list(c.values()),float)/total
        vals=(len(c),len({a for a,b in c}),len({b for a,b in c}),
              round(10000*float(p.max())),round(10000*float(-(p*np.log2(p)).sum())),
              round(10000*sum(v for (a,b),v in c.items() if a in topo.external or b in topo.external)/total))
        for f,v in zip(CONTEXT_FIELDS,vals):out["context",d,op,f]=int(v)
    return out

def context_features(c):
    return {"context_"+d+"_"+op+"_"+f: math.log1p(c["context",d,op,f]) if f in ("pairs","sources","destinations")
            else c["context",d,op,f]/10000.
            for d in ("in","out") for op in OPS for f in CONTEXT_FIELDS}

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

def processor_features(c):
    """Generic node processing health derived only from local KIE counters."""
    messages=float(c["proc","messages"])
    busy_ms=float(c["proc","busy_us"])/1000.
    queue_ms=float(c["proc","queue_us"])/1000.
    return {"proc_messages":math.log1p(messages),
            "proc_busy_ms":math.log1p(busy_ms),
            "proc_queue_ms":math.log1p(queue_ms)}

def link_health_features(c,degree):
    """Derive link activity and errors from traffic observed by this node."""
    peers={k[1] for k,v in c.items() if k[0] in ("in","out") and v>0}
    return {"link_active_fraction":len(peers)/max(degree,1),
            "link_errors":math.log1p(c[("link_errors",)])}

def residual(a,b):
    return abs(a-b)/max(a+b,1)

def peer_evidence(n,topo,fresh,op):
    """Count-aware, directional evidence from independent neighbors.
    Residuals are symmetric at a single edge; corroboration across edges
    supplies attribution evidence, not proof of which endpoint is wrong.
    """
    if n not in fresh:return [np.nan]*6+[0.,0.]
    c=fresh[n];a=[];b=[];edges=[]
    for p in topo.adj[n]:
        if p not in fresh:continue
        aa=bb=0
        for d,opp in (("in","out"),("out","in")):
            x=c[d,p,op];y=fresh[p][opp,n,op];a.append(x);b.append(y);aa+=x;bb+=y
        if aa+bb>=10:edges.append((bb-aa)/max(aa+bb,1))
    if not a:return [np.nan]*6+[0.,0.]
    a=np.asarray(a,float);b=np.asarray(b,float);total=float((a+b).sum());gap=b-a
    # Noise-normalized difference; no train/test or label-dependent quantities.
    signed=float(gap.sum()/math.sqrt(1+.02*total))
    return [float(np.abs(gap).sum()/max(total,1)),signed,
        float(np.max(np.abs(gap)/np.sqrt(1+.02*(a+b)))),
        float(np.mean(np.asarray(edges)>.05)) if edges else np.nan,
        float(np.mean(np.asarray(edges)<-.05)) if edges else np.nan,
        float(np.median(edges)) if edges else np.nan,float(len(edges)),math.log1p(total)]

EDGE_ROLES=("SP","STP","SCP","IGW","EXT")

def edge_context(topo,n,fresh,peer=False):
    """Fixed-dimensional summaries of counters already present in KIE.
    The peer branch sees only independent fresh adjacent-node reports.
    No packet tap, extra transmission, or scenario metadata is used.
    """
    result={}
    adjacent=sorted(topo.adj[n])
    available=[p for p in adjacent if p in fresh] if peer else adjacent if n in fresh else []
    for direction,opposite in (("in","out"),("out","in")):
        for op in OPS:
            stem="edge_"+("peer" if peer else "own")+"_"+direction+"_"+op
            x=np.asarray([fresh[p][opposite,n,op] if peer else fresh[n][direction,p,op] for p in available],float)
            total=x.sum()
            result[stem+"_coverage"]=len(available)/max(len(adjacent),1)
            result[stem+"_volume"]=math.log1p(total) if len(x) else np.nan
            q=x/total if total>0 else np.zeros(len(x))
            result[stem+"_max"]=float(q.max()) if len(q) else np.nan
            result[stem+"_entropy"]=float(-np.sum(q[q>0]*np.log2(q[q>0]))) if len(q) else np.nan
            for role in EDGE_ROLES:
                result[stem+"_role_"+role]=float(sum(v for p,v in zip(available,q) if topo.nodes[p].role==role)) if len(q) else np.nan
    return result

def stage_features(c):
    return {"stage_reported_"+d+"_"+op+"_"+str(j):math.log1p(c["stage",d,op,j])
        for d in ("in","out") for op in OPS for j in range(stage_count(op))}

def observe(h,epoch,include_tap=True):
    topo=h.e.topo;out=[]
    # Independent, imperfect tap observations, restricted to an explicitly
    # privileged experimental arm; not used by the ordinary hierarchy.
    observed_tap={n:measured(h.e.tap[epoch,n],np.random.default_rng(
        np.random.SeedSequence([h.seed,700,epoch,n])),miss=.012,extra=.005)
        for n in topo.monitored} if include_tap else {}
    names=("weighted","signed","strength","positive_fraction","negative_fraction","median","edges","volume")
    for n in topo.monitored:
        row={"nid":n,"role":topo.nodes[n].role}
        row.update({"local_"+k:v for k,v in features(h.local[n]).items()})
        if getattr(topo,"processing_telemetry_enabled",False):
            row.update({"local_"+k:v for k,v in processor_features(h.local[n]).items()})
        if getattr(topo,"context_enabled",False):row.update({"local_"+k:v for k,v in context_features(h.local[n]).items()})
        if getattr(topo,"flow_history_enabled",False):row.update({"local_"+k:v for k,v in history_features(h.local[n]).items()})
        stamp,c=h.last.get(n,(-1,Counter()))
        row["kie_age"]=epoch-stamp if stamp>=0 else np.nan
        row["kie_received"]=int(n in h.fresh);row["kie_rtt"]=h.rtt.get(n,np.nan)
        row.update({"reported_"+k:v if stamp>=0 else np.nan for k,v in features(c).items()})
        if getattr(topo,"processing_telemetry_enabled",False):
            row.update({"reported_"+k:v if stamp>=0 else np.nan for k,v in processor_features(c).items()})
        if getattr(topo,"fault_telemetry_enabled",False):
            row.update({"reported_"+k:v if n in h.fresh else np.nan
                        for k,v in link_health_features(c,len(topo.adj[n])).items()})
        if getattr(topo,"context_enabled",False):row.update({"reported_"+k:v if stamp>=0 else np.nan for k,v in context_features(c).items()})
        if getattr(topo,"flow_history_enabled",False):row.update({"reported_"+k:v if stamp>=0 else np.nan for k,v in history_features(c).items()})
        for op in OPS:
            diffs=[];taps=[];ta=tb=tgap=0
            for p in topo.adj[n]:
                for d,opp in (("in","out"),("out","in")):
                    if n not in h.fresh:continue
                    a=c[d,p,op]
                    if p in h.fresh:
                        b=h.fresh[p][opp,n,op];diffs.append(residual(a,b))
                    if include_tap:
                        b=observed_tap[n][d,p,op];taps.append(residual(a,b))
                        ta+=a;tb+=b;tgap+=abs(a-b)
            row["peer_"+op]=max(diffs,default=np.nan)
            row["peer_support_"+op]=len(diffs)
            for k,v in zip(names,peer_evidence(n,topo,h.fresh,op)):
                row["peer_"+k+"_"+op]=v
            row["tap_"+op]=max(taps,default=np.nan)
            row["tap_weighted_"+op]=tgap/max(ta+tb,1) if taps else np.nan
            row["tap_signed_"+op]=(tb-ta)/math.sqrt(1+.02*(ta+tb)) if taps else np.nan
        peers=[features(h.fresh[p])["log_in"] for p in h.fresh if p!=n and topo.nodes[p].zone==topo.nodes[n].zone and topo.nodes[p].role==topo.nodes[n].role]
        row["zone_in"]=features(c)["log_in"]-np.median(peers) if peers and n in h.fresh else np.nan
        if getattr(topo,"stage_enabled",False):
            row.update({k:v if n in h.fresh else np.nan for k,v in stage_features(c).items()})
        if getattr(topo,"edge_context_enabled",False):
            row.update(edge_context(topo,n,h.fresh))
            row.update(edge_context(topo,n,h.fresh,True))
        out.append(row)
    return out
