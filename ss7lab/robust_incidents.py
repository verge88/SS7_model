"""V12: mixed-lifetime training, robust calibration, paired held-out evaluation.

The earlier V11 test is used only to motivate this design. No V11 rows
are used in training or calibration. All models and data are synthetic.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import hybrid_incidents as V8
from . import degradation_evidence as V9
from . import lifecycle_diagnosis as V10
from . import lifetime_stress as V11
from . import fault_diagnosis as P
from . import fault_diagnosis_health as V2
from . import incident_allocation as A
from . import incident_diagnosis as V3
from . import route_diagnosis as V7

TRAIN=tuple(range(92001,92007))
CAL=tuple(range(92101,92107))
TEST=tuple(range(92201,92207))
CONDITIONS=V11.CONDITIONS
ARMS=("frozen","recalibrated","retrained")
PRIMARY_BUDGET=.007
TOTAL_BUDGET=.008
META=V8.META
HEADS=V8.HEADS
assert len(set(TRAIN+CAL+TEST))==18
assert not set(TRAIN+CAL+TEST)&set(V8.TRAIN+V8.CAL+V8.TEST+V9.TEST+V10.TRAIN+V10.CAL+V10.TEST+V11.TEST)

def split(seed):
    for name,g in (("train",TRAIN),("cal",CAL),("test",TEST)):
        if seed in g:return name
    raise ValueError(seed)

def profile(seed):
    g={"train":TRAIN,"cal":CAL,"test":TEST}[split(seed)]
    return V8.PROFILES[g.index(seed)%3]

def condition_for(seed):
    g={"train":TRAIN,"cal":CAL}[split(seed)]
    return CONDITIONS[g.index(seed)//3]

def read(root,seeds,condition=None):
    ds=[];cols=None;source={}
    for seed in seeds:
        cnd=condition if condition is not None else condition_for(seed)
        p=root/f"v12-{split(seed)}-{cnd}-{seed}"
        c=json.loads((p/"columns.json").read_text())
        d=pd.read_pickle(p/"data.pkl")
        m=json.loads((p/"transport.json").read_text())
        assert len(c)==1227 and list(d.columns)==META+c
        assert d.seed.nunique()==1 and int(d.seed.iloc[0])==seed
        assert not d.duplicated(["seed","nid","t"]).any()
        assert m["seed"]==seed and m["profile"]==profile(seed)
        assert m["memory_model"]["lifetime_profile"]==cnd
        if cols is None:cols=c
        assert cols==c
        ds.append(d)
        source[str(seed)]=dict(condition=cnd,profile=profile(seed),
            hashes={k:V9.sha(p/k) for k in ("data.pkl","columns.json","transport.json")},
            background_digest=m["background_digest"],fault_episodes=m["fault_episodes"],
            memory=m["memory_model"],kie_wire_bytes=m["kie_wire_bytes"],
            probe_wire_bytes=m["probe_wire_bytes"])
    return pd.concat(ds,ignore_index=True),cols,source

def sample(d):
    # Identical weighting policy and normal sample limit as V8/V10.
    ids=[];ab=V2.any_label(d)
    for seed in TRAIN:
        m=d.seed.eq(seed).to_numpy()
        pos=np.flatnonzero(m&ab);neg=np.flatnonzero(m&~ab)
        rng=np.random.default_rng(np.random.SeedSequence([seed,920100]))
        ids.extend(np.union1d(pos,rng.choice(neg,min(2500,len(neg)),replace=False)))
    return d.iloc[np.sort(ids)].reset_index(drop=True)

def fit(d,cols):
    print("FIT MULTICLASS",len(d),len(cols),flush=True)
    main=V8.fit_main(d,cols)
    print("FIT SPECIALISTS",flush=True)
    roles=V8.fit_roles(d,cols[:1181])
    technical={}
    for h in V8.CAUSES+("any",):
        print("FIT",h,flush=True)
        technical[h]=V2.fit_any(d,cols) if h=="any" else P.fit(d,cols,h)
    return dict(features=cols,main=main,roles=roles,technical=technical)

def scores(d,b):
    s=V8.main_scores(d,b["main"])
    s["compromise"]=np.maximum(s["compromise"],V8.score_roles(d,b["roles"]))
    x=P.matrix(d,b["features"])
    for h,m in b["technical"].items():s[h]=m.predict_proba(x)[:,1]
    assert set(s)==set(HEADS)
    return s

def old_scores(d,b,mem):
    s=V10.common_scores(d,b)
    m=mem["lifecycle"]
    s["memory_leak"]=m["model"].predict_proba(P.matrix(d,m["features"]))[:,1]
    assert set(s)==set(HEADS)
    return s

def decisions(s,cut,evidence,evidence_cut):
    p,state,_=V7.decide(s,cut)
    alarm=evidence>evidence_cut
    p2,state2=V11.augment_decision(p,state,alarm)
    return p2,state2,alarm

def metrics(d,p,state,alarm):
    a=np.logical_or.reduce([p[h] for h in V3.ATTACKS])
    f=np.logical_or.reduce([p[h] for h in V8.CAUSES])
    y=V2.any_label(d);ta=P.labels(d,"attack");tf=d.fault.ne("none").to_numpy()
    truth=2*ta.astype(int)+tf.astype(int)
    z=dict(any_alert=P.confusion(y,state!=0),attack_union=P.confusion(ta,a),
        fault_union=P.confusion(tf,f),exposure=P.confusion(V9.target(d),alarm),
        joint=pd.crosstab(truth,state).reindex(index=range(4),columns=range(5),fill_value=0).to_numpy().tolist(),
        constraints=A.report_constraints(d,p,V8.CAUSES),heads={},by_seed={},
        fault_only_as_attack=int((~ta&tf&a).sum()),
        attack_only_as_fault=int((ta&~tf&f).sum()),
        unknown=int((state==4).sum()))
    for h in HEADS[:-1]:
        yh,ids,end,total=A.episode_index(d,h)
        hit=end[p[h][end]&p[h][end-1]&p[h][end-2]]
        z["heads"][h]=dict(test=P.confusion(yh,p[h]),episodes=total,
            detected=int(len(np.unique(ids[hit]))))
    ep=P.episode_detection(d,a,"attack")
    z["attack_episodes"]=dict(episodes=len(ep),detected=sum(x["detected"] for x in ep))
    for h in ("compromise","processor_fault"):
        e=[x for x in V9.episodes(d,alarm) if x["kind"]==h]
        z.setdefault("exposure_episodes",{})[h]=dict(total=len(e),detected=sum(x["detected"] for x in e))
    for seed in sorted(d.seed.unique()):
        ix=d.seed.eq(seed).to_numpy()
        z["by_seed"][str(seed)]=dict(any_alert=P.confusion(y[ix],(state!=0)[ix]),
            memory=P.confusion(d.fault.eq("memory_leak").to_numpy()[ix],p["memory_leak"][ix]))
    return z

def calibrate(d,s,evidence):
    cuts,search=A.choose(d,s,{h:1. for h in HEADS},V8.CAUSES,budget=PRIMARY_BUDGET)
    p,state,_=V7.decide(s,cuts)
    assert all(v["false_alerts"]<=v["limit"] for v in A.report_constraints(d,p,V8.CAUSES,PRIMARY_BUDGET).values())
    ec=V9.calibrate(d,evidence,state,budget=TOTAL_BUDGET)
    p,state,alarm=decisions(s,cuts,evidence,ec)
    assert all(v["false_alerts"]<=v["limit"] for v in A.report_constraints(d,p,V8.CAUSES,TOTAL_BUDGET).values())
    return dict(cuts=cuts,evidence_cut=ec,search=search,metrics=metrics(d,p,state,alarm))

def train(root,model_dir,mem_dir,evidence_dir,out):
    b,mem,ev,old_cut,hashes=V11.load_models(model_dir,mem_dir,evidence_dir)
    d,cols,source_train=read(root,TRAIN)
    assert cols[:1219]==b["features"] and cols==mem["lifecycle"]["features"]
    q=sample(d);del d
    trained=fit(q,cols);n=len(q);del q
    cal,c,source_cal=read(root,CAL);assert c==cols
    evidence=V9.score(cal,ev,"pooled")
    old=old_scores(cal,b,mem)
    original=mem["lifecycle"]["thresholds"]
    p,state,alarm=decisions(old,original,evidence,old_cut)
    result=dict(source=V11.SOURCE,source_hashes=hashes,train=list(TRAIN),cal=list(CAL),
        test=list(TEST),train_rows=n,features=cols,primary_budget=PRIMARY_BUDGET,total_budget=TOTAL_BUDGET,
        source_train=source_train,source_cal=source_cal,arms={
            "frozen":dict(cuts=original,evidence_cut=old_cut,metrics=metrics(cal,p,state,alarm))})
    print("CALIBRATE FROZEN SCORES",flush=True)
    result["arms"]["recalibrated"]=calibrate(cal,old,evidence)
    print("CALIBRATE RETRAINED SCORES",flush=True)
    result["arms"]["retrained"]=calibrate(cal,scores(cal,trained),evidence)
    out.mkdir(parents=True,exist_ok=True)
    joblib.dump(trained,out/"robust.joblib",compress=2)
    result["model_sha256"]=V9.sha(out/"robust.joblib")
    (out/"calibration.json").write_text(json.dumps(result,indent=2))
    print("CALIBRATION COMPLETE",json.dumps({a:r["metrics"]["any_alert"] for a,r in result["arms"].items()}),flush=True)

def evaluate(root,condition,model_dir,mem_dir,evidence_dir,calibration,out):
    b,mem,ev,old_cut,hashes=V11.load_models(model_dir,mem_dir,evidence_dir)
    r=json.loads((calibration/"calibration.json").read_text())
    assert r["source_hashes"]==hashes and r["test"]==list(TEST)
    assert r["train"]==list(TRAIN) and r["cal"]==list(CAL)
    assert r["model_sha256"]==V9.sha(calibration/"robust.joblib")
    assert r["arms"]["frozen"]["cuts"]==mem["lifecycle"]["thresholds"]
    assert r["arms"]["frozen"]["evidence_cut"]==old_cut
    m=joblib.load(calibration/"robust.joblib")
    d,cols,transport=read(root,TEST,condition)
    assert cols==r["features"]==m["features"]==mem["lifecycle"]["features"]
    old=old_scores(d,b,mem);new=scores(d,m);evidence=V9.score(d,ev,"pooled")
    out.mkdir(parents=True,exist_ok=True)
    pred=d[META].copy();pred["degradation_score"]=evidence
    res=dict(condition=condition,test=list(TEST),source_hashes=hashes,
        calibration_sha256=V9.sha(calibration/"calibration.json"),model_sha256=r["model_sha256"],
        transport=transport,arms={})
    for arm in ARMS:
        q=r["arms"][arm]
        p,state,alarm=decisions(new if arm=="retrained" else old,q["cuts"],evidence,q["evidence_cut"])
        res["arms"][arm]=metrics(d,p,state,alarm)
        pred[arm+"_decision"]=state;pred[arm+"_degradation"]=alarm
        for h in HEADS:pred[arm+"_"+h+"_alarm"]=p[h]
    pred.to_csv(out/"predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("TEST",condition,json.dumps({a:z["any_alert"] for a,z in res["arms"].items()}),flush=True)

def aggregate(root,out):
    ds=[root/f"v12-result-{c}" for c in CONDITIONS]
    reports=[json.loads((d/"summary.json").read_text()) for d in ds]
    for k in ("test","source_hashes","calibration_sha256","model_sha256"):
        assert reports[0][k]==reports[1][k],k
    ps=[pd.read_csv(d/"predictions.csv") for d in ds]
    pd.testing.assert_frame_equal(ps[0][META],ps[1][META],check_exact=True)
    for seed in TEST:
        for k in ("background_digest","fault_episodes"):
            assert reports[0]["transport"][str(seed)][k]==reports[1]["transport"][str(seed)][k],(seed,k)
    out.mkdir(parents=True,exist_ok=True)
    result=dict(test=list(TEST),conditions=dict(zip(CONDITIONS,reports)))
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    for condition,p in zip(CONDITIONS,ps):p.to_csv(out/(condition+"_predictions.csv"),index=False)
    compact={c:{a:{**{k:v[k] for k in ("any_alert","attack_episodes","fault_union","heads","joint","exposure_episodes","by_seed","fault_only_as_attack","attack_only_as_fault","unknown")},
        "violations":{k:x for k,x in v["constraints"].items() if x["false_alerts"]>x["limit"]}}
        for a,v in r["arms"].items()} for c,r in zip(CONDITIONS,reports)}
    print("V12",json.dumps(compact,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","train","evaluate","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=CONDITIONS)
    for k in ("input","model","memory","evidence","calibration"):p.add_argument("--"+k,type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="world":
        assert a.condition in CONDITIONS
        if split(a.seed)!="test":assert condition_for(a.seed)==a.condition
        V8.generate(a.seed,a.out,profile(a.seed),memory_lifecycle=True,memory_lifetime_profile=a.condition)
    elif a.mode=="train":train(a.input,a.model,a.memory,a.evidence,a.out)
    elif a.mode=="evaluate":evaluate(a.input,a.condition,a.model,a.memory,a.evidence,a.calibration,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
