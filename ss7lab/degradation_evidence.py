"""V9: processor degradation evidence, not attribution of malicious intent.
Frozen V8 causes; new physical-channel calibration on old CAL only.
All worlds and counters are synthetic.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import hybrid_incidents as V8
from . import fault_diagnosis as P
from . import fault_diagnosis_health as V2
from . import route_diagnosis as V7
from . import incident_allocation as A
from . import incident_diagnosis as V3
from . import hybrid_cascade_benchmark as C

TEST=(89201,89202,89203,89204,89205,89206)
TRAIN=V8.TRAIN
CAL=V8.CAL
ROLES=V8.ROLES
BASE=["health_proc_messages","health_proc_busy_per_message","health_proc_queue_per_message",
      "health_proc_busy_per_message_delta10","health_proc_queue_per_message_delta10"]
POOLED=BASE+["role_"+r for r in ROLES]
ARMS=("pooled","by_role")
BUDGET=.01
SOURCE=Path(__file__).resolve().parents[1]/"docs"/"degradation-source.json"
assert not set(TEST)&set(V8.TRAIN+V8.CAL+V8.TEST)

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def target(d):
    return d.attack.eq("compromise").to_numpy()|d.fault.eq("processor_fault").to_numpy()

def available(d):
    return (d.health_proc_valid.eq(1)&d.health_proc_messages.gt(0)&
            np.isfinite(d.health_proc_busy_per_message)&np.isfinite(d.health_proc_queue_per_message)).to_numpy()

def fit_one(d,features):
    y=target(d).astype(int);p=y>0
    assert p.any() and (~p).any()
    # Compromise takes precedence for weighting only when both labels occur.
    uid=d.seed.astype(str)+":"+np.where(d.attack.eq("compromise"),"a:"+d.episode.astype(str),"f:"+d.fault_episode.astype(str))
    cnt=uid[p].value_counts();w=np.ones(len(d))
    w[p]=1/uid[p].map(cnt).to_numpy()
    return C.fit_one(P.matrix(d,features),y,w,features,C.hgb())

def fit(d):
    q=d.loc[available(d)]
    return dict(pooled=fit_one(q,POOLED),by_role={r:fit_one(q[q.role.eq(r)],BASE) for r in ROLES})

def prob(d,b):
    return b["model"].predict_proba(b["imputer"].transform(P.matrix(d,b["columns"])))[:,1]

def score(d,b,arm):
    av=available(d);s=np.full(len(d),-1.,dtype=float)
    if arm=="pooled":
        if av.any():s[av]=prob(d.loc[av],b["pooled"])
    else:
        for role in ROLES:
            ix=av&d.role.eq(role).to_numpy()
            if ix.any():s[ix]=prob(d.loc[ix],b["by_role"][role])
    assert np.isfinite(s).all()
    return s

def frozen(d,b):
    scores=V8.main_scores(d,b["main"])
    scores["compromise"]=np.maximum(scores["compromise"],V8.score_roles(d,b["roles"]))
    x=P.matrix(d,b["features"])
    for h,m in b["technical"].items():scores[h]=m.predict_proba(x)[:,1]
    assert set(scores)==set(V8.HEADS)
    p,state,_=V7.decide(scores,b["thresholds"]["hybrid"])
    return p,state

def allowed_cut(s,k):
    # At most k strict exceedances. Zero floor prevents unavailable scores.
    assert 0<=k
    s=np.sort(np.asarray(s,float))
    return max(0.,float(s[len(s)-k-1])) if len(s)>k else 0.

def calibrate(d,s,state,budget=BUDGET):
    """Fixed V8 alarms; constrain extra alarms AND standalone exposure FPR.
    No threshold can undo a prior budget violation. Fail explicitly.
    """
    y=target(d);normal=~V2.any_label(d);already=state!=0
    thresholds=[0.];rules=[]
    for seed in sorted(d.seed.unique()):
        m=d.seed.eq(seed).to_numpy()
        n=m&normal;limit=int(np.floor(budget*n.sum()))
        used=int((n&already).sum())
        assert used<=limit,("frozen CAL budget",seed,used,limit)
        extra=n&~already
        thresholds.append(allowed_cut(s[extra],limit-used))
        # Nonexposure windows stratified by other incident presence.
        for other in (False,True):
            ix=m&~y&(V2.any_label(d)==other)
            if ix.any():thresholds.append(allowed_cut(s[ix],int(np.floor(budget*ix.sum()))))
        rules.append((n,limit))
    cut=max(thresholds)
    p=s>cut
    for ix,k in rules:assert int((ix&(already|p)).sum())<=k
    for seed in d.seed.unique():
        for other in (False,True):
            ix=d.seed.eq(seed).to_numpy()&~y&(V2.any_label(d)==other)
            assert int((ix&p).sum())<=int(np.floor(budget*ix.sum()))
    return cut

def episodes(d,p):
    rows=[]
    for h in ("compromise","processor_fault"):
        key="episode" if h=="compromise" else "fault_episode"
        ix=d.attack.eq(h) if h=="compromise" else d.fault.eq(h)
        q=d.loc[ix,["seed","nid","t",key]].copy();q["alarm"]=p[ix.to_numpy()]
        for ident,g in q.groupby(["seed","nid",key]):
            g=g.sort_values("t")
            a=g.alarm.to_numpy();t=g.t.to_numpy()
            hit=np.flatnonzero(a[2:]&a[1:-1]&a[:-2]&(t[2:]-t[:-2]==2))+2
            rows.append(dict(kind=h,seed=int(ident[0]),node=int(ident[1]),episode=int(ident[2]),
                detected=bool(len(hit)),delay_windows=int(t[hit[0]]-t[0]) if len(hit) else None))
    return rows

def metrics(d,p,state,base_p):
    y=target(d);av=available(d)
    z=dict(exposure=P.confusion(y,p),exposure_available=P.confusion(y[av],p[av]),
        unavailable=int((~av).sum()),positive_unavailable=int((y&~av).sum()),
        any_alert=P.confusion(V2.any_label(d),state!=0),strata={},by_seed={},episodes={})
    # Explicitly separate cause decisions, physical evidence and abstention.
    comp=d.attack.eq("compromise").to_numpy();fault=d.fault.eq("processor_fault").to_numpy()
    for a in (False,True):
        for f in (False,True):
            ix=(comp==a)&(fault==f)
            z["strata"][f"compromise={int(a)},processor_fault={int(f)}"]=dict(
                windows=int(ix.sum()),evidence=int((ix&p).sum()),
                compromise_alarm=int((ix&base_p["compromise"]).sum()),
                technical_alarm=int((ix&base_p["processor_fault"]).sum()),
                unknown_alarm=int((ix&(state==4)).sum()))
    for seed in sorted(d.seed.unique()):
        ix=d.seed.eq(seed).to_numpy()
        z["by_seed"][str(seed)]=dict(any_alert=P.confusion(V2.any_label(d)[ix],(state!=0)[ix]),
            exposure=P.confusion(y[ix],p[ix]))
    ep=episodes(d,p);q=episodes(d,state!=0)
    for h in ("compromise","processor_fault"):
        a=[x for x in ep if x["kind"]==h];b=[x for x in q if x["kind"]==h]
        delays=[x["delay_windows"] for x in a if x["detected"]]
        z["episodes"][h]=dict(total=len(a),evidence=sum(x["detected"] for x in a),
            any_alert=sum(x["detected"] for x in b),
            median_evidence_delay_windows=float(np.median(delays)) if delays else None)
    return z,ep

def read_frozen(root,model_dir):
    source=json.loads(SOURCE.read_text())
    meta=json.loads((model_dir/"summary.json").read_text())
    assert meta["train"]==list(TRAIN) and meta["cal"]==list(CAL)
    assert meta["feature_count"]==1219
    for seed in TRAIN+CAL:
        for k,v in meta["source"][str(seed)].items():
            assert sha(root/str(seed)/k)==v,(seed,k)
    b=joblib.load(model_dir/"models.joblib")
    assert len(b["features"])==1219 and b["thresholds"]["hybrid"]==meta["arms"]["health_hybrid"]["thresholds"]
    return b,source

def train(root,model_dir,out):
    b,source=read_frozen(root,model_dir)
    d,cols=V8.read(root,TRAIN)
    # Same training sample as V8, including all competing faults.
    q=V8.sample(d);del d
    assert cols==b["features"] and set(POOLED)<=set(cols)
    models=fit(q);del q
    cal,c=V8.read(root,CAL);assert c==cols
    p,state=frozen(cal,b)
    # Independently reproduce the source CAL primary confusion before extension.
    expected=json.loads((model_dir/"summary.json").read_text())["arms"]["health_hybrid"]["calibration"]["any_alert"]
    assert P.confusion(V2.any_label(cal),state!=0)==expected
    cuts={};res=dict(source=source,source_model_sha256=sha(model_dir/"models.joblib"),
        train=list(TRAIN),cal=list(CAL),test=list(TEST),budget=BUDGET,arms={})
    res["arms"]["v8"]=metrics(cal,p["compromise"]|p["processor_fault"],state,p)[0]
    for arm in ARMS:
        s=score(cal,models,arm);cuts[arm]=calibrate(cal,s,state)
        alarm=s>cuts[arm];decision=np.where((state==0)&alarm,4,state)
        res["arms"][arm]=metrics(cal,alarm,decision,p)[0]
    res["thresholds"]=cuts
    out.mkdir(parents=True,exist_ok=True)
    joblib.dump(models,out/"evidence.joblib",compress=2)
    res["evidence_sha256"]=sha(out/"evidence.joblib")
    (out/"calibration.json").write_text(json.dumps(res,indent=2))
    print("CALIBRATION",json.dumps(res,indent=2),flush=True)

def evaluate(root,model_dir,calibration,out):
    b=joblib.load(model_dir/"models.joblib");cal=json.loads((calibration/"calibration.json").read_text())
    assert cal["source_model_sha256"]==sha(model_dir/"models.joblib")
    assert cal["evidence_sha256"]==sha(calibration/"evidence.joblib")
    assert cal["test"]==list(TEST)
    models=joblib.load(calibration/"evidence.joblib")
    d,c=V8.read(root,TEST);assert c==b["features"]
    p,state=frozen(d,b)
    res=dict(source=cal["source"],train=list(TRAIN),cal=list(CAL),test=list(TEST),thresholds=cal["thresholds"],arms={})
    pred=d[V8.META].copy();pred["v8_decision"]=state
    pred["processor_observation_available"]=available(d)
    for h in V8.HEADS:pred["v8_"+h+"_alarm"]=p[h]
    base=p["compromise"]|p["processor_fault"]
    res["arms"]["v8"],ep=metrics(d,base,state,p)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(ep).to_csv(out/"v8_episodes.csv",index=False)
    for arm in ARMS:
        s=score(d,models,arm);alarm=s>cal["thresholds"][arm]
        decision=np.where((state==0)&alarm,4,state)
        assert np.array_equal(decision[state!=0],state[state!=0])
        res["arms"][arm],ep=metrics(d,alarm,decision,p)
        res["arms"][arm]["additional_unknown"]=int(((state==0)&alarm).sum())
        res["arms"][arm]["additional_true_incident"]=int(((state==0)&alarm&V2.any_label(d)).sum())
        res["arms"][arm]["additional_exposure"]=int(((state==0)&alarm&target(d)).sum())
        pred[arm+"_score"]=s;pred[arm+"_evidence"]=alarm;pred[arm+"_decision"]=decision
        pd.DataFrame(ep).to_csv(out/(arm+"_episodes.csv"),index=False)
    pred.to_csv(out/"predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    (out/"calibration.json").write_text(json.dumps(cal,indent=2))
    print("V9",json.dumps(res,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","train","evaluate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--input",type=Path)
    p.add_argument("--model",type=Path);p.add_argument("--calibration",type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="world":
        assert a.seed in TEST
        V8.generate(a.seed,a.out,V8.PROFILES[TEST.index(a.seed)%3])
    elif a.mode=="train":train(a.input,a.model,a.out)
    else:evaluate(a.input,a.model,a.calibration,a.out)
if __name__=="__main__":main()
