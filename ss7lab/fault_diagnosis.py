"""Pilot: separate attack and fault heads, independent world splits.
No raw engine state, scenario fields, taps, or undelivered local reports
enter the feature matrix. This is not a replacement for the thesis hybrid.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from .simulator import simulate
from .fault_scenarios import FAULTS
from . import detectors as D

TRAIN=(81001,81002,81003,81004)
CAL=(81101,81102)
TEST=(81201,81202)
HEADS=("attack","link_failure","processor_fault")
assert len(set(TRAIN+CAL+TEST))==8

def prepare(d):
    # Drop privileged sources BEFORE history construction.
    d=d.drop(columns=[c for c in d if c.startswith(("local_","tap_"))])
    d=D.prepare(d)
    cols=[c for c in d if c.startswith(("reported_","peer_","kie_","zone_","role_"))]
    # Add causal processing history (existing D.prepare omits these counters).
    groups=D.groups(d)
    extra={}
    for c in ("reported_proc_messages","reported_proc_busy_ms","reported_proc_queue_ms"):
        for w in (10,60):
            old=d[c].groupby(groups).transform(lambda s:s.shift(1).rolling(w,min_periods=5).mean())
            extra[c+"_delta"+str(w)]=d[c]-old
    d=pd.concat([d,pd.DataFrame(extra)],axis=1)
    cols+=list(extra)
    assert len(cols)==len(set(cols)) and not any(c.startswith(("local_","tap_","fault_")) for c in cols)
    return d,cols

def generate(seed,out):
    d,_,m=simulate(seed,hours=6,profile="legacy",replay=True,node_processing=True,
                   processing_telemetry=True,benign_processor_noise=True,technical_faults=True)
    d,cols=prepare(d)
    assert d.attack.ne("normal").any() and d.fault.ne("none").any()
    assert (d.attack.ne("normal")&d.fault.ne("none")).any()
    out.mkdir(parents=True,exist_ok=True)
    d[["seed","nid","t","role","attack","episode","fault","fault_episode"]+cols].to_pickle(out/"data.pkl")
    (out/"columns.json").write_text(json.dumps(cols))
    (out/"transport.json").write_text(json.dumps(m,indent=2))
    print("WORLD",seed,len(d),len(cols),d.groupby(["attack","fault"]).size().to_dict(),flush=True)

def load(root,seeds):
    ds=[];cols=None
    for s in seeds:
        p=root/str(s)
        c=json.loads((p/"columns.json").read_text())
        d=pd.read_pickle(p/"data.pkl")
        assert d.seed.nunique()==1 and int(d.seed.iloc[0])==s
        if cols is None:cols=c
        assert cols==c
        ds.append(d)
    return pd.concat(ds,ignore_index=True),cols

def labels(d,head):
    return d.attack.ne("normal").to_numpy() if head=="attack" else d.fault.eq(head).to_numpy()

def matrix(d,cols):
    x=d[cols].to_numpy(dtype=np.float32,copy=True)
    x[~np.isfinite(x)]=np.nan
    return x

def fit(d,cols,head,baseline=False):
    if baseline:d=d[d.fault.eq("none")].copy()
    y=labels(d,head)
    assert y.any() and (~y).any()
    w=np.ones(len(d))
    ids=d.seed.astype(str)+":"+d["episode" if head=="attack" else "fault_episode"].astype(str)
    cnt=ids[y].value_counts()
    w[y]=1/ids[y].map(cnt).to_numpy()
    for k in (False,True):w[y==k]*=len(y)/(2*w[y==k].sum())
    est=HistGradientBoostingClassifier(max_iter=90,learning_rate=.07,max_leaf_nodes=15,
        min_samples_leaf=40,l2_regularization=9,early_stopping=False,random_state=42)
    est.fit(matrix(d,cols),y,sample_weight=w)
    return est

def cut(scores,budget=.01):
    """Strict exceedance; ties cannot exceed the empirical budget."""
    s=np.sort(np.asarray(scores,float))
    assert len(s) and np.isfinite(s).all()
    k=int(np.floor(len(s)*budget))
    return float(s[len(s)-k-1])

def threshold(d,s,head,baseline=False):
    y=labels(d,head)
    neg=~y
    # Calibrate separately across worlds and clean / competing incident strata.
    # A legacy comparator has never seen fault-only training or calibration.
    strata=d.fault.ne("none").to_numpy() if head=="attack" else d.attack.ne("normal").to_numpy()
    cuts=[]
    for seed in sorted(d.seed.unique()):
        for flag in (False,True):
            if baseline and flag:continue
            ix=neg&(d.seed.to_numpy()==seed)&(strata==flag)
            if ix.any():cuts.append(cut(s[ix]))
    return max(cuts)

def confusion(y,p):
    return dict(tp=int((y&p).sum()),fn=int((y&~p).sum()),
                fp=int((~y&p).sum()),tn=int((~y&~p).sum()))

def episode_detection(d,p,head):
    key="episode" if head=="attack" else "fault_episode"
    subset=d.loc[labels(d,head),["seed","nid","t",key]].copy()
    subset["alarm"]=p[labels(d,head)]
    detected=[]
    for ident,g in subset.groupby(["seed","nid",key]):
        g=g.sort_values("t")
        a=g.alarm.to_numpy();t=g.t.to_numpy()
        hit=np.flatnonzero(a[2:]&a[1:-1]&a[:-2]&(t[2:]-t[:-2]==2))+2
        detected.append(dict(seed=int(ident[0]),node=int(ident[1]),episode=int(ident[2]),
            detected=bool(len(hit)),delay_windows=int(t[hit[0]]-t[0]) if len(hit) else None))
    return detected

def evaluate(root,out):
    train,cols=load(root,TRAIN);cal,c=load(root,CAL);test,t=load(root,TEST)
    assert c==t==cols
    out.mkdir(parents=True,exist_ok=True)
    res={"splits":dict(train=TRAIN,cal=CAL,test=TEST),"features":len(cols),"heads":{}}
    models={};pred={};raw_scores={}
    res["world_rows"]={str(int(k)):int(v) for k,v in pd.concat([train,cal,test]).groupby("seed").size().items()}
    for name in ("attack_only_baseline",)+HEADS:
        baseline=name=="attack_only_baseline";head="attack" if baseline else name
        m=fit(train,cols,head,baseline)
        cs=m.predict_proba(matrix(cal,cols))[:,1]
        th=threshold(cal,cs,head,baseline)
        ts=m.predict_proba(matrix(test,cols))[:,1]
        y=labels(test,head);p=ts>th;pred[name]=p;raw_scores[name]=ts
        ep=episode_detection(test,p,head)
        strata={}
        for a in (False,True):
            for f in (False,True):
                ix=(test.attack.ne("normal").to_numpy()==a)&(test.fault.ne("none").to_numpy()==f)
                strata[f"attack={int(a)},fault={int(f)}"]=confusion(y[ix],p[ix])
        res["heads"][name]=dict(threshold=th,calibration=confusion(labels(cal,head),cs>th),
            test=confusion(y,p),strata=strata,episodes=len(ep),detected=sum(x["detected"] for x in ep))
        # Report class-conditioned performance, not just aggregate attack recall.
        details={}
        for key in ("attack","fault"):
            details[key]={}
            for kind in sorted(test[key].unique()):
                ix=test[key].eq(kind).to_numpy()
                details[key][str(kind)]=confusion(y[ix],p[ix])
        res["heads"][name]["by_incident"]=details
        pd.DataFrame(ep).to_csv(out/(name+"_episodes.csv"),index=False)
        models[name]=(m,th)
    a=pred["attack"];f=pred["link_failure"]|pred["processor_fault"]
    true_a=test.attack.ne("normal").to_numpy();true_f=test.fault.ne("none").to_numpy()
    res["joint_confusion"]=pd.crosstab(2*true_a.astype(int)+true_f,2*a.astype(int)+f).reindex(index=range(4),columns=range(4),fill_value=0).to_numpy().tolist()
    res["joint_order"]=["neither","fault_only","attack_only","both"]
    for k,p in pred.items():
        test[k+"_alarm"]=p
        test[k+"_score"]=raw_scores[k]
    test[["seed","nid","t","attack","episode","fault","fault_episode"]+
         [k+s for k in pred for s in ("_alarm","_score")]].to_csv(out/"predictions.csv",index=False)
    joblib.dump(dict(columns=cols,models=models),out/"models.joblib",compress=2)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    p.add_argument("--input",type=Path,default=Path("worlds"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.seed is None:evaluate(a.input,a.out)
    else:
        assert a.seed in TRAIN+CAL+TEST
        generate(a.seed,a.out)
if __name__=="__main__":main()
