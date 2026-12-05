"""V4: constrained per-channel calibration on frozen V3 models.

No V3 test samples enter calibration. V4 uses fresh, disjoint test worlds.
The objective rewards correct incident-class detection, not intent inference
from physically indistinguishable states. Simulation only.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import incident_diagnosis as V3
from . import fault_diagnosis as P
from . import fault_diagnosis_health as V2

BUDGET=.01
FRACTIONS=(0.,.0001,.00025,.0005,.001,.002,.003,.004,.005,.006,.007,.008,.009,.01)

def bits(a):
    return int.from_bytes(np.packbits(np.asarray(a,dtype=bool),bitorder="little").tobytes(),"little")

def constraints(d,causes,budget=BUDGET):
    HEADS=V3.ATTACKS+tuple(causes)+("any",)
    """Match V3 joint normal and union-attack budgets, plus individual
    fault-head negative strata used in V3's initial calibration.
    """
    a=P.labels(d,"attack");f=d.fault.ne("none").to_numpy()
    res=[]
    def add(name,heads,ix):
        n=int(ix.sum())
        if n:res.append((name,tuple(heads),ix,int(np.floor(budget*n))))
    for seed in sorted(d.seed.unique()):
        m=d.seed.eq(seed).to_numpy()
        add(f"{seed}:normal_all",HEADS,m&~a&~f)
        for flag in (False,True):
            add(f"{seed}:attack_negative_fault_{int(flag)}",V3.ATTACKS,m&~a&(f==flag))
            for h in causes:
                add(f"{seed}:{h}_negative_attack_{int(flag)}",(h,),m&~P.labels(d,h)&(a==flag))
    return res

def report_constraints(d,p,causes,budget=BUDGET):
    return {name:dict(windows=int(ix.sum()),
                      false_alerts=int(np.logical_or.reduce([p[h][ix] for h in hs]).sum()),
                      limit=limit)
            for name,hs,ix,limit in constraints(d,causes,budget)}

def episode_index(d,h):
    y=V3.target(d,h)
    key="episode" if h in V3.ATTACKS else "fault_episode"
    ids=pd.factorize(pd.MultiIndex.from_frame(d[["seed","nid",key]]))[0]
    t=d.t.to_numpy()
    ok=y[2:]&y[1:-1]&y[:-2]&(ids[2:]==ids[1:-1])&(ids[2:]==ids[:-2])&(t[2:]-t[1:-1]==1)&(t[1:-1]-t[:-2]==1)
    end=np.flatnonzero(ok)+2
    total=len(np.unique(ids[y]))
    assert total>0 and y.any()
    return y,ids,end,total

def utility(p,info):
    y,ids,end,total=info
    hit=end[p[end]&p[end-1]&p[end-2]]
    return .6*len(np.unique(ids[hit]))/total+.4*float(p[y].mean())

def choose(d,scores,shared,causes,budget=BUDGET,fixed=None):
    """Finite search over empirical per-channel cuts. Exact bitset union
    constraints, deterministic multi-start coordinate ascent. No test data.
    """
    HEADS=V3.ATTACKS+tuple(causes)+("any",)
    assert 0<=budget<=BUDGET
    rules=constraints(d,causes,budget)
    fixed=np.zeros(len(d),bool) if fixed is None else np.asarray(fixed,dtype=bool)
    assert fixed.shape==(len(d),)
    fixedbits=bits(fixed)
    hard=[(name,hs,bits(ix),limit,fixedbits if name.endswith(":normal_all") else 0) for name,hs,ix,limit in rules]
    for name,_,m,limit,f in hard:
        assert (f&m).bit_count()<=limit,("fixed evidence exceeds budget",name)
    normal=~V2.any_label(d);positive=bits(~normal);npos=int((~normal).sum())
    infos={h:episode_index(d,h) for h in HEADS if h!="any"}
    opts={}
    for h in HEADS:
        s=np.asarray(scores[h],float)
        assert np.isfinite(s).all() and (s>=0).all() and (s<=1).all()
        own=[ix for _,hs,ix,_ in rules if h in hs]
        # Each candidate is individually feasible in every containing constraint.
        ths={1.,float(min(shared[h],1.))}
        for frac in FRACTIONS:
            ths.add(max(P.cut(s[ix],frac) for ix in own))
        rows=[]
        for th in sorted(ths,reverse=True):
            p=s>th;b=bits(p)
            if any(((b|f)&m).bit_count()>limit for _,hs,m,limit,f in hard if h in hs):continue
            u=utility(p,infos[h]) if h!="any" else 0.
            rows.append((float(th),b,float(u)))
        assert rows and rows[0][0]==1.
        opts[h]=rows
    def objective(sel):
        b={h:opts[h][sel[h]][1] for h in HEADS}
        allbits=fixedbits
        for v in b.values():allbits|=v
        for _,hs,m,limit,f in hard:
            u=f
            for h in hs:u|=b[h]
            if (u&m).bit_count()>limit:return None
        values=[opts[h][sel[h]][2] for h in HEADS if h!="any"]
        # Prioritize macro class-correct episode/window utility; retain generic
        # detection even when attribution is uncertain. No guarantee of optimum.
        macro=float(np.mean(values));any_recall=(allbits&positive).bit_count()/npos
        fp=(allbits&bits(normal)).bit_count()
        return (round(.75*macro+.25*any_recall,12),round(macro,12),
                round(any_recall,12),-fp)
    off={h:0 for h in HEADS}
    start_shared={h:next((i for i,(v,_,_) in enumerate(opts[h]) if v==min(shared[h],1.)),0) for h in HEADS}
    starts=[off]
    if objective(start_shared) is not None:starts.append(start_shared)
    best=None;bestobj=None;trace=[]
    orders=(HEADS,tuple(reversed(HEADS)),("any",)+HEADS[:-1])
    for start in starts:
        for order in orders:
            sel=start.copy();old=objective(sel)
            assert old is not None
            for sweep in range(12):
                changed=False
                for h in order:
                    choice=sel[h];value=old
                    for i in range(len(opts[h])):
                        candidate=sel.copy();candidate[h]=i
                        q=objective(candidate)
                        if q is not None and q>value:choice,value=i,q
                    if choice!=sel[h]:
                        sel[h]=choice;old=value;changed=True
                if not changed:break
            trace.append(dict(order=list(order),objective=list(old),sweeps=sweep+1))
            if bestobj is None or old>bestobj:best,bestobj=sel.copy(),old
    cuts={h:opts[h][best[h]][0] for h in HEADS}
    p={h:scores[h]>cuts[h] for h in HEADS}
    checks=report_constraints(d,{**p,"any":p["any"]|fixed},causes,budget)
    assert all(v["false_alerts"]<=v["limit"] for v in checks.values())
    return cuts,dict(objective=list(bestobj),candidate_counts={h:len(opts[h]) for h in HEADS},trace=trace,constraints=checks)

