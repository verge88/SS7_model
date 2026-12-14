"""Paired, offline SS7 service-continuity experiment. Run from repository root."""
import csv, json, os, random, statistics, sys
from pathlib import Path
from collections import Counter
import numpy as np
from ss7lab.network import Engine, Topology, DT
from ss7lab.monitor import Hierarchy

OUT=Path("survival-results")
OUT.mkdir(exist_ok=True)
assert DT==30
START, STOP, END=90,270,360
MODES=("none","threshold","central","zonal")
SEEDS=range(56101,56141)
SCENARIOS=(128000,16000,4000)

def demand(t,seed):
    r=random.Random(seed)
    groups=[[n for n in t.ends if t.nodes[n].zone==i] for i in range(3)]
    stream=[]
    for i in range(END*16):
        zone=int(r.random()<.25)
        stream.append(((i+r.random())/16,r.choice(groups[zone]),r.choice(groups[zone+1]),r.choice(("voice","sms","location"))))
    return stream

class Audit(Counter):
    # Evaluation only; no per-transaction audit fields enter the controller.
    def __init__(self,e):
        super().__init__()
        self.e=e
        self.finish=None
    def __setitem__(self,k,v):
        if k=="completed": self.finish=self.e.now
        super().__setitem__(k,v)

def trigger(reports,ends):
    for n in ends:
        if n not in reports: continue
        c=reports[n]
        lost=sum(v for k,v in c.items() if k[0]=="timeout")
        done=sum(v for k,v in c.items() if k[0]=="complete")
        if lost>=2 and lost>=.05*(done+lost): return True
    return False

def run(seed,cap,mode,lag,traffic):
    t=Topology(seed)
    a,b=t.masters[:2]
    assert (a,b) in t.links
    if mode=="central": t.owner={n:a for n in t.monitored}
    e=Engine(t,seed+100000)
    h=Hierarchy(e,seed) if mode in ("central","zonal") else None
    ctrl={"alarm":None,"switch":None}
    def capacity(v):
        for u,w in [(a,b),(b,a)]: t.links[u,w]=(v,t.links[u,w][1])
    def submit(i,u,v,op):
        alt=ctrl["switch"] is not None
        e.audit[i]=Audit(e)
        e.transaction(u,v,op,1,choice=int(alt),audit=(i,-1))
    def switch(): ctrl["switch"]=e.now
    def decide(epoch):
        # Same fixed decision time and rule. Threshold uses ideal direct counters.
        reports=h.fresh if h else {n:e.stats[epoch,n] for n in t.ends}
        if ctrl["alarm"] is None and trigger(reports,t.ends):
            ctrl["alarm"]=e.now
            e.at(e.now+lag,switch)
    def observe(epoch):
        if h: h.poll(epoch,{n:e.stats[epoch,n].copy() for n in t.monitored})
        e.at(e.now+2,decide,epoch)
    e.at(START,capacity,cap)
    e.at(STOP,capacity,128000)
    for i,(ts,u,v,op) in enumerate(traffic): e.at(ts,submit,i,u,v,op)
    if mode!="none":
        for sec in range(30,END,30): e.at(sec,observe,sec//30-1)
    e.run(END+40)
    good=np.zeros(12,dtype=int)
    for i,(ts,*_) in enumerate(traffic):
        x=e.audit[i]
        assert x["completed"]+x["failed"]==1
        good[int(ts//DT)]+=int(x.finish is not None and x.finish-ts<=2)
    q=good[3:9]/480
    alarm=ctrl["alarm"]
    sw=ctrl["switch"]
    def delay(v): return v-START if cap<128000 and v is not None and START<=v<STOP else None
    bits=sum(v for (key,kind),v in e.bits.items() if kind=="kie")
    return dict(seed=seed,capacity=cap,mode=mode,lag=lag,offered=2880,success=int(sum(good[3:9])),
        Q_pct=100*q.mean(),lost=2880-int(sum(good[3:9])),
        K90_pct=100*np.mean(q>=.90),K95_pct=100*np.mean(q>=.95),K99_pct=100*np.mean(q>=.99),
        below95_s=30*int(sum(q<.95)),alarm_s=delay(alarm),switch_s=delay(sw),
        alert_any=int(alarm is not None),kie_hop_bytes=bits//8,
        **{"Q%d_pct"%(j+1):100*v for j,v in enumerate(q)})

def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def summarize(rows):
    by={(r["seed"],r["capacity"],r["mode"],r["lag"]):r for r in rows}
    assert len(by)==len(rows)
    rng=np.random.default_rng(5509)
    summary=[]
    for cap in SCENARIOS:
        for lag in (5,35):
            for m in MODES:
                group=[by[s,cap,m,lag if m!="none" else 0] for s in SEEDS]
                def avg(k):
                    v=[r[k] for r in group if r[k] is not None]
                    return statistics.mean(v) if v else None
                row=dict(capacity=cap,lag=lag,mode=m,n=len(group),
                    alerted=sum(r["alert_any"] for r in group),during=sum(r["alarm_s"] is not None for r in group))
                for k in ("Q_pct","lost","K90_pct","K95_pct","K99_pct","below95_s","alarm_s","switch_s","kie_hop_bytes"):
                    row[k]=avg(k)
                for other in (["none","central"] if m=="zonal" else ["none"]):
                    for k in ("Q_pct","K95_pct"):
                        delta=np.array([r[k]-by[r["seed"],cap,other,0 if other=="none" else lag][k] for r in group])
                        prefix=k+"_vs_"+other
                        row[prefix]=delta.mean()
                        row[prefix+"_lo"],row[prefix+"_hi"]=np.percentile(rng.choice(delta,(10000,len(delta))).mean(1),[2.5,97.5])
                summary.append(row)
    summary.sort(key=lambda r: -len(r))
    write("summary.csv",summary)

if __name__=="__main__":
    rows=[]
    assert not trigger({},[1])
    assert trigger({1:Counter({("timeout","sms"):2,("complete","sms"):38})},[1])
    for seed in SEEDS:
        traffic=demand(Topology(seed),seed)
        for cap in SCENARIOS:
            for m in MODES:
                for lag in ((0,) if m=="none" else (5,35)):
                    rows.append(run(seed,cap,m,lag,traffic))
        print(seed,len(rows),flush=True)
    write("runs.csv",rows)
    summarize(rows)
    (OUT/"meta.json").write_text(json.dumps(dict(commit=os.getenv("GITHUB_SHA"),numpy=np.__version__,python=sys.version,seed_first=min(SEEDS),seed_last=max(SEEDS))))
