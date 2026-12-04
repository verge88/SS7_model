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

TRAIN=V3.TRAIN
CAL=V3.CAL
TEST=(84201,84202,84203,84204)
HEADS=V3.ATTACKS+V3.CAUSES+("any",)
FRACTIONS=(0.,.0001,.00025,.0005,.001,.002,.003,.004,.005,.006,.007,.008,.009,.01)
BUDGET=.01
SOURCE_RUN=47359074177
SOURCE_ARTIFACT=15854911131
CAL_ARTIFACTS=(15852973857,15852349998)
assert not set(TEST)&set(V3.TRAIN+V3.CAL+V3.TEST+P.TRAIN+P.CAL+P.TEST+V2.TRAIN+V2.CAL+V2.TEST)

def bits(a):
    return int.from_bytes(np.packbits(np.asarray(a,dtype=bool),bitorder="little").tobytes(),"little")

def constraints(d):
    """Match V3 joint normal and union-attack budgets, plus individual
    fault-head negative strata used in V3's initial calibration.
    """
    a=P.labels(d,"attack");f=d.fault.ne("none").to_numpy()
    res=[]
    def add(name,heads,ix):
        n=int(ix.sum())
        if n:res.append((name,tuple(heads),ix,int(np.floor(BUDGET*n))))
    for seed in sorted(d.seed.unique()):
        m=d.seed.eq(seed).to_numpy()
        add(f"{seed}:normal_all",HEADS,m&~a&~f)
        for flag in (False,True):
            add(f"{seed}:attack_negative_fault_{int(flag)}",V3.ATTACKS,m&~a&(f==flag))
            for h in V3.CAUSES:
                add(f"{seed}:{h}_negative_attack_{int(flag)}",(h,),m&~P.labels(d,h)&(a==flag))
    return res

def report_constraints(d,p):
    return {name:dict(windows=int(ix.sum()),
                      false_alerts=int(np.logical_or.reduce([p[h][ix] for h in hs]).sum()),
                      limit=limit)
            for name,hs,ix,limit in constraints(d)}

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

def choose(d,scores,shared):
    """Finite search over empirical per-channel cuts. Exact bitset union
    constraints, deterministic multi-start coordinate ascent. No test data.
    """
    rules=constraints(d)
    hard=[(name,hs,bits(ix),limit) for name,hs,ix,limit in rules]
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
            if any((b&m).bit_count()>limit for _,hs,m,limit in hard if h in hs):continue
            u=utility(p,infos[h]) if h!="any" else 0.
            rows.append((float(th),b,float(u)))
        assert rows and rows[0][0]==1.
        opts[h]=rows
    def objective(sel):
        b={h:opts[h][sel[h]][1] for h in HEADS}
        allbits=0
        for v in b.values():allbits|=v
        for _,hs,m,limit in hard:
            u=0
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
    checks=report_constraints(d,p)
    assert all(v["false_alerts"]<=v["limit"] for v in checks.values())
    return cuts,dict(objective=list(bestobj),candidate_counts={h:len(opts[h]) for h in HEADS},trace=trace,constraints=checks)

def digest(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def load_model(path):
    b=joblib.load(path)["extended_specialized"]
    assert tuple(b["attack_heads"])==V3.ATTACKS
    assert len(b["columns"])==337 and set(b["models"])==set(HEADS)
    return b

def score(d,b):
    x=P.matrix(d,b["columns"])
    return {h:b["models"][h].predict_proba(x)[:,1] for h in HEADS}

def calibration(root,model,out):
    d,c=P.load(root,CAL);b=load_model(model)
    assert c==b["columns"]
    s=score(d,b);shared=b["thresholds"]
    cuts,search=choose(d,s,shared)
    out.mkdir(parents=True,exist_ok=True)
    res=dict(source_run=SOURCE_RUN,model_artifact=SOURCE_ARTIFACT,
             cal_artifacts=list(CAL_ARTIFACTS),model_file_sha256=digest(model),
             train=list(TRAIN),cal=list(CAL),test=list(TEST),budget=BUDGET,
             shared=shared,optimized=cuts,search=search,cal_results={})
    for name,q in (("shared",shared),("optimized",cuts)):
        p,state=V3.decisions(s,q,V3.ATTACKS)
        res["cal_results"][name]=V3.summarize(d,p,state,V3.ATTACKS)
        res["cal_results"][name]["constraints"]=report_constraints(d,p)
    (out/"calibration.json").write_text(json.dumps(res,indent=2))
    print("CALIBRATION",json.dumps(res,indent=2),flush=True)

def evaluate(root,model,calfile,out):
    b=load_model(model);cal=json.loads(calfile.read_text())
    assert cal["source_run"]==SOURCE_RUN and cal["model_file_sha256"]==digest(model)
    assert tuple(cal["cal"])==CAL and tuple(cal["test"])==TEST
    assert cal["shared"]==b["thresholds"]
    d,c=P.load(root,TEST);assert c==b["columns"]
    s=score(d,b);out.mkdir(parents=True,exist_ok=True)
    res=dict(train=list(TRAIN),cal=list(CAL),test=list(TEST),source_run=SOURCE_RUN,
             model_file_sha256=digest(model),calibration_file_sha256=digest(calfile),
             arms={},test_rows=len(d))
    pred=d[V2.META].copy()
    for name in ("shared","optimized"):
        q=cal[name];p,state=V3.decisions(s,q,V3.ATTACKS)
        z=V3.summarize(d,p,state,V3.ATTACKS)
        z["thresholds"]=q;z["test_constraints"]=report_constraints(d,p)
        z["per_seed"]={}
        for seed in TEST:
            ix=d.seed.eq(seed).to_numpy()
            z["per_seed"][str(seed)]=P.confusion(V2.any_label(d)[ix],(state!=0)[ix])
        z["inactive_heads"]=[h for h in HEADS if q[h]>=1.]
        z["correct_class_episode_macro"]=float(np.mean([v["detected"]/v["episodes"] for v in z["attack_by_class"].values()]+
            [z["heads"][h]["detected"]/z["heads"][h]["episodes"] for h in V3.CAUSES]))
        res["arms"][name]=z
        pred[name+"_decision"]=state
        for h in HEADS:pred[name+"_"+h+"_alarm"]=p[h]
    for h,v in s.items():pred[h+"_score"]=v
    pred.to_csv(out/"predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    (out/"calibration.json").write_text(json.dumps(cal,indent=2))
    print("TEST",json.dumps(res,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","calibrate","evaluate"),required=True)
    p.add_argument("--seed",type=int)
    p.add_argument("--input",type=Path,default=Path("worlds"))
    p.add_argument("--model",type=Path)
    p.add_argument("--calibration",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="world":
        assert a.seed in TEST;V3.generate(a.seed,a.out)
    elif a.mode=="calibrate":calibration(a.input,a.model,a.out)
    else:evaluate(a.input,a.model,a.calibration,a.out)
if __name__=="__main__":main()
