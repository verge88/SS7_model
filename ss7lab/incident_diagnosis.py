"""V3: separate physical evidence from inferred cause, paired fresh-world study.
Offline defensive simulator only. No fault schedule fields enter model features.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from . import fault_diagnosis as P
from . import fault_diagnosis_health as V2
from .simulator import CLASSES

TRAIN=(83001,83002,83003,83004)
CAL=(83101,83102)
TEST=(83201,83202,83203,83204)
BASE=V2.HEADS
ATTACKS=tuple(CLASSES)
CAUSES=("link_failure","processor_fault")
assert len(set(TRAIN+CAL+TEST))==10
assert not set(TRAIN+CAL+TEST)&set(P.TRAIN+P.CAL+P.TEST+V2.TRAIN+V2.CAL+V2.TEST)

def edge_features(edges):
    # Explicitly exclude the evaluation-only failed flag.
    x=edges[["seed","t","u","v","available","alarm"]].copy()
    a=x.rename(columns={"u":"nid"}).drop(columns="v")
    b=x.rename(columns={"v":"nid"}).drop(columns="u")
    z=pd.concat([a,b],ignore_index=True)
    g=z.groupby(["seed","nid","t"],sort=False)
    q=g.agg(health_edge_count=("alarm","size"),
            health_edge_observed=("available","sum"),health_edge_down=("alarm","sum")).reset_index()
    q["health_edge_coverage"]=q.health_edge_observed/q.health_edge_count
    q["health_edge_down_fraction"]=q.health_edge_down/q.health_edge_observed.replace(0,np.nan)
    return q

def augment(d,edges):
    q=edge_features(edges)
    d=d.merge(q,on=["seed","nid","t"],how="left",sort=False,validate="one_to_one")
    assert d.health_edge_count.notna().all()
    # Both observations must be current; disagreement is evidence, not proof.
    valid=d.kie_received.eq(1)&d.kie_age.eq(0)&d.health_proc_valid.eq(1)
    n=np.expm1(d.health_proc_messages)
    r=np.expm1(d.reported_proc_messages)
    d["health_count_gap"]=(d.health_proc_messages-d.reported_proc_messages).where(valid)
    for k in ("busy","queue"):
        ext=d["health_proc_"+k+"_per_message"]
        rep=np.expm1(d["reported_proc_"+k+"_ms"])*1000/r.where(r>0)
        d["health_"+k+"_rate_gap"]=(np.log1p(ext)-np.log1p(rep)).where(valid&(n>0)&(r>0))
        total=np.log1p(ext*n/1000)
        d["health_"+k+"_total_gap"]=(total-d["reported_proc_"+k+"_ms"]).where(valid&(n>0))
    return d

def generate(seed,out):
    V2.generate(seed,out)
    d=pd.read_pickle(out/"data.pkl")
    cols=json.loads((out/"columns.json").read_text())
    d=augment(d,pd.read_csv(out/"edges.csv"))
    extra=[c for c in d if c.startswith("health_") and c not in cols]
    assert len(extra)==10 and len(cols)==327
    d[V2.META+cols+extra].to_pickle(out/"data.pkl")
    (out/"columns.json").write_text(json.dumps(cols+extra))
    print("AUGMENT",seed,len(cols+extra),flush=True)

def target(d,h):
    if h in ATTACKS:return d.attack.eq(h).to_numpy()
    if h=="any":return V2.any_label(d)
    return P.labels(d,h)

def fit_class(d,cols,h):
    y=target(d,h);assert y.any() and (~y).any()
    w=np.ones(len(d))
    ids=d.seed.astype(str)+":"+d.episode.astype(str)
    cnt=ids[y].value_counts();w[y]=1/ids[y].map(cnt).to_numpy()
    for k in (False,True):w[y==k]*=len(y)/(2*w[y==k].sum())
    est=HistGradientBoostingClassifier(max_iter=90,learning_rate=.07,max_leaf_nodes=15,
        min_samples_leaf=40,l2_regularization=9,early_stopping=False,random_state=42)
    est.fit(P.matrix(d,cols),y,sample_weight=w)
    return est

def family_cut(d,s,negative,budget=.01,strata=None):
    vals=[]
    for seed in sorted(d.seed.unique()):
        for flag in ((False,True) if strata is not None else (False,)):
            ix=negative&(d.seed.to_numpy()==seed)
            if strata is not None:ix&=(strata==flag)
            if ix.any():vals.append(P.cut(s[ix],budget))
    assert vals
    return max(vals)

def calibrate(d,scores,attack_heads,budget=.01):
    # First calibrate each attack head on all attack negatives, including faults.
    # Then control the union of attack heads on the same negative strata.
    not_attack=~P.labels(d,"attack");fault=d.fault.ne("none").to_numpy()
    normal=~V2.any_label(d)
    cuts={h:family_cut(d,scores[h],not_attack,budget,fault) for h in attack_heads}
    margins=np.max(np.column_stack([scores[h]-cuts[h] for h in attack_heads]),axis=1)
    shift=max(0.,family_cut(d,margins,not_attack,budget,fault))
    for h in attack_heads:cuts[h]+=shift
    for h in CAUSES:cuts[h]=P.threshold(d,scores[h],h)
    cuts["any"]=family_cut(d,scores["any"],normal,budget)
    # A shared additional margin gives a per-CAL-world joint alarm budget.
    # All head decisions are strict; equality at the threshold is not an alarm.
    union=np.max(np.column_stack([scores[h]-v for h,v in cuts.items()]),axis=1)
    joint=max(0.,family_cut(d,union,normal,budget))
    cuts={h:float(v+joint) for h,v in cuts.items()}
    for seed in d.seed.unique():
        ix=normal&(d.seed.to_numpy()==seed)
        assert np.mean(np.logical_or.reduce([scores[h][ix]>v for h,v in cuts.items()]))<=budget+1e-12
        for flag in (False,True):
            ix=not_attack&(d.seed.to_numpy()==seed)&(fault==flag)
            if ix.any():
                assert np.mean(np.logical_or.reduce([scores[h][ix]>cuts[h] for h in attack_heads]))<=budget+1e-12
    return cuts

def decisions(scores,cuts,attack_heads):
    pred={h:scores[h]>v for h,v in cuts.items()}
    pred["attack_union"]=np.logical_or.reduce([pred[h] for h in attack_heads])
    a=pred["attack_union"];f=pred["link_failure"]|pred["processor_fault"]
    state=np.where(a&f,3,np.where(a,2,np.where(f,1,np.where(pred["any"],4,0))))
    return pred,state

def summarize(d,pred,state,attack_heads):
    actual=2*P.labels(d,"attack").astype(int)+d.fault.ne("none").to_numpy().astype(int)
    res=dict(any_alert=P.confusion(V2.any_label(d),state!=0),
        joint=pd.crosstab(actual,state).reindex(index=range(4),columns=range(5),fill_value=0).to_numpy().tolist(),
        heads={})
    for h in ("attack_union",)+CAUSES:
        k="attack" if h=="attack_union" else h
        ep=P.episode_detection(d,pred[h],k)
        res["heads"][h]=dict(test=P.confusion(target(d,k),pred[h]),episodes=len(ep),detected=sum(x["detected"] for x in ep))
    res["attack_by_class"]={}
    for h in ATTACKS:
        ix=d.attack.eq(h).to_numpy()
        # Correct class-specific decision requires same head in three consecutive intervals.
        # Aggregate comparator has no class-specific output.
        a=pred[h] if h in attack_heads else pred["attack_union"]
        ep=P.episode_detection(d,a&ix,"attack")
        selected={(int(r.seed),int(r.nid),int(r.episode)) for r in d.loc[ix,["seed","nid","episode"]].drop_duplicates().itertuples(index=False)}
        ep=[x for x in ep if (x["seed"],x["node"],x["episode"]) in selected]
        res["attack_by_class"][h]=dict(windows=int(ix.sum()),attack_alerts=int(pred["attack_union"][ix].sum()),
            class_alerts=int(a[ix].sum()) if h in attack_heads else None,episodes=len(ep),detected=sum(x["detected"] for x in ep))
    return res

def stress_target(d):
    # Scheduled exposure to the shared processor derating mechanism, not intent.
    return d.attack.eq("compromise").to_numpy()|d.fault.eq("processor_fault").to_numpy()

def stress_evidence(cal,test):
    col="health_proc_busy_per_message";out=np.zeros(len(test),bool)
    avail=test.health_proc_valid.eq(1).to_numpy()&np.isfinite(test[col].to_numpy())
    cuts={}
    for role in sorted(cal.role.unique()):
        ix=cal.role.eq(role).to_numpy()&~stress_target(cal)&cal.health_proc_valid.eq(1).to_numpy()&np.isfinite(cal[col].to_numpy())
        th=family_cut(cal,cal[col].to_numpy(),ix,.01)
        cuts[role]=th
        out|=avail&test.role.eq(role).to_numpy()&(test[col].to_numpy()>th)
    return out,avail,cuts

def evaluate(root,out):
    train,cols=P.load(root,TRAIN);cal,c=P.load(root,CAL);test,t=P.load(root,TEST)
    assert c==t==cols and len(cols)==337
    out.mkdir(parents=True,exist_ok=True)
    res=dict(splits=dict(train=TRAIN,cal=CAL,test=TEST),arms={},physical={},
             truth_order=["neither","fault_only","attack_only","both"],
             decision_order=["neither","fault_only","attack_only","both","unknown"])
    preds=test[V2.META].copy();saved={}
    for feature_arm,features in (("v2",cols[:327]),("extended",cols)):
        cache={}
        for h in BASE+(ATTACKS if feature_arm=="extended" else ()):
            model=V2.fit_any(train,features) if h=="any" else fit_class(train,features,h) if h in ATTACKS else P.fit(train,features,h)
            cs=model.predict_proba(P.matrix(cal,features))[:,1]
            ts=model.predict_proba(P.matrix(test,features))[:,1]
            cache[h]=(model,cs,ts)
        for label,heads in ((feature_arm+"_aggregate",("attack",)),)+((("extended_specialized",ATTACKS),) if feature_arm=="extended" else ()):
            use=heads+CAUSES+("any",)
            cs={h:cache[h][1] for h in use};ts={h:cache[h][2] for h in use}
            cuts=calibrate(cal,cs,heads)
            cp,cd=decisions(cs,cuts,heads);tp,td=decisions(ts,cuts,heads)
            z=summarize(test,tp,td,heads);z["thresholds"]=cuts;z["features"]=len(features)
            z["cal_any_alert"]=P.confusion(V2.any_label(cal),cd!=0)
            z["cal_by_seed"]={str(int(s)):P.confusion(V2.any_label(cal)[cal.seed.eq(s)],(cd!=0)[cal.seed.eq(s)]) for s in CAL}
            z["per_test_seed"]={str(int(s)):P.confusion(V2.any_label(test)[test.seed.eq(s)],(td!=0)[test.seed.eq(s)]) for s in TEST}
            res["arms"][label]=z
            saved[label]=dict(columns=features,models={h:cache[h][0] for h in use},thresholds=cuts,attack_heads=heads)
            preds[label+"_decision"]=td
            for h in use:preds[label+"_"+h+"_score"]=ts[h]
    e=pd.concat([pd.read_csv(root/str(s)/"edges.csv") for s in TEST],ignore_index=True)
    av=e.available.to_numpy(bool);y=e.failed.to_numpy(bool);p=e.alarm.to_numpy(bool)
    res["physical"]["edge_reachability"]=dict(all=P.confusion(y,p),available=P.confusion(y[av],p[av]),unknown=int((~av).sum()))
    p,av,cuts=stress_evidence(cal,test);y=stress_target(test)
    res["physical"]["processing_exposure"]=dict(all=P.confusion(y,p),available=P.confusion(y[av],p[av]),
        unknown=int((~av).sum()),thresholds_us_per_message=cuts,
        by_scheduled_cause={})
    for a in (False,True):
        for f in (False,True):
            ix=(test.attack.eq("compromise").to_numpy()==a)&(test.fault.eq("processor_fault").to_numpy()==f)
            res["physical"]["processing_exposure"]["by_scheduled_cause"][f"compromise={int(a)},processor_fault={int(f)}"]=P.confusion(y[ix],p[ix])
    preds["processing_evidence"]=p;preds["processing_available"]=av
    preds["adjacent_edge_unreachable"]=test.health_edge_down.gt(0)
    preds["edge_coverage"]=test.health_edge_coverage
    preds.to_csv(out/"predictions.csv",index=False);e.to_csv(out/"edge_predictions.csv",index=False)
    joblib.dump(saved,out/"models.joblib",compress=2)
    (out/"summary.json").write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int)
    p.add_argument("--input",type=Path,default=Path("worlds"));p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.seed is None:evaluate(a.input,a.out)
    else:
        assert a.seed in TRAIN+CAL+TEST
        generate(a.seed,a.out)
if __name__=="__main__":main()
