"""V10: paired sampled allocator-lifetime evidence study.
Common frozen V8 non-memory scores; newly fit paired memory heads.
Both arms jointly recalibrated on new CAL, never on TEST.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import hybrid_incidents as V8
from . import degradation_evidence as V9
from . import fault_diagnosis as P
from . import fault_diagnosis_health as V2
from . import incident_allocation as A
from . import route_diagnosis as V7
from . import incident_diagnosis as V3
from .simulator import simulate

TRAIN=(90001,90002,90003,90004,90005,90006)
CAL=(90101,90102,90103)
TEST=(90201,90202,90203,90204,90205,90206)
ARMS=("base","lifecycle")
HEADS=V8.HEADS
assert len(set(TRAIN+CAL+TEST))==15
assert not set(TRAIN+CAL+TEST)&set(V8.TRAIN+V8.CAL+V8.TEST+V9.TEST)

def profile(seed):
    for group in (TRAIN,CAL,TEST):
        if seed in group:return V8.PROFILES[group.index(seed)%3]
    raise ValueError(seed)

def read(root,seeds):
    d,c=P.load(root,seeds);assert len(c)==1227
    assert not d.duplicated(["seed","nid","t"]).any()
    assert all(k.startswith("life_") for k in c[1219:])
    return d,c

def sample(d):
    # Identical samples for both memory models, all abnormal rows and
    # a deterministic ordinary sample per training world.
    ids=[]
    for seed in TRAIN:
        m=d.seed.eq(seed).to_numpy();ab=V2.any_label(d)
        pos=np.flatnonzero(m&ab);neg=np.flatnonzero(m&~ab)
        rng=np.random.default_rng(np.random.SeedSequence([seed,900100]))
        ids.extend(np.union1d(pos,rng.choice(neg,min(2500,len(neg)),replace=False)))
    return d.iloc[np.sort(ids)].reset_index(drop=True)

def common_scores(d,b):
    s=V8.main_scores(d,b["main"])
    s["compromise"]=np.maximum(s["compromise"],V8.score_roles(d,b["roles"]))
    x=P.matrix(d,b["features"])
    for h,m in b["technical"].items():
        if h!="memory_leak":s[h]=m.predict_proba(x)[:,1]
    assert set(s)==set(HEADS)-{"memory_leak"}
    return s

def metrics(d,scores,cuts):
    p,state,a=V7.decide(scores,cuts)
    y=d.fault.eq("memory_leak").to_numpy()
    z=dict(any_alert=P.confusion(V2.any_label(d),state!=0),
        attack_union=P.confusion(P.labels(d,"attack"),a),
        memory=P.confusion(y,p["memory_leak"]),
        constraints=A.report_constraints(d,p,V8.CAUSES),heads={})
    ep=P.episode_detection(d,a,"attack")
    z["attack_episodes"]=dict(episodes=len(ep),detected=sum(x["detected"] for x in ep))
    for h in HEADS[:-1]:
        info=A.episode_index(d,h);_,ids,end,total=info
        hit=end[p[h][end]&p[h][end-1]&p[h][end-2]]
        z["heads"][h]=dict(test=P.confusion(V3.target(d,h),p[h]),episodes=total,
            detected=int(len(np.unique(ids[hit]))))
    actual=2*P.labels(d,"attack").astype(int)+d.fault.ne("none").to_numpy().astype(int)
    z["joint"]=pd.crosstab(actual,state).reindex(index=range(4),columns=range(5),fill_value=0).to_numpy().tolist()
    z["by_profile"]={}
    for name in V8.PROFILES:
        ix=d.seed.map(profile).eq(name).to_numpy()
        z["by_profile"][name]=dict(any_alert=P.confusion(V2.any_label(d)[ix],(state!=0)[ix]),
            memory=P.confusion(y[ix],p["memory_leak"][ix]))
    return z,p,state

def train(root,model_dir,out):
    b=joblib.load(model_dir/"models.joblib")
    assert len(b["features"])==1219
    d,cols=read(root,TRAIN);assert cols[:1219]==b["features"]
    q=sample(d);del d
    cal,c=read(root,CAL);assert c==cols
    common=common_scores(cal,b)
    out.mkdir(parents=True,exist_ok=True)
    res=dict(train=list(TRAIN),cal=list(CAL),test=list(TEST),train_rows=len(q),
        source_run=47374831858,source_artifact=15863566463,
        source_model_sha256=V9.sha(model_dir/"models.joblib"),arms={},source={})
    for s in TRAIN+CAL:
        res["source"][str(s)]={k:V9.sha(root/str(s)/k) for k in ("data.pkl","columns.json","transport.json")}
    saved={}
    for arm,features in (("base",cols[:1219]),("lifecycle",cols)):
        print("FIT MEMORY",arm,len(features),flush=True)
        m=P.fit(q,features,"memory_leak")
        scores={**common,"memory_leak":m.predict_proba(P.matrix(cal,features))[:,1]}
        cuts,search=A.choose(cal,scores,{h:1. for h in HEADS},V8.CAUSES)
        z,_,_=metrics(cal,scores,cuts);z.update(thresholds=cuts,search=search,features=len(features))
        res["arms"][arm]=z
        saved[arm]=dict(model=m,features=features,thresholds=cuts)
    joblib.dump(saved,out/"memory_models.joblib",compress=2)
    res["memory_models_sha256"]=V9.sha(out/"memory_models.joblib")
    (out/"calibration.json").write_text(json.dumps(res,indent=2))
    print("CALIBRATION",json.dumps(res,indent=2),flush=True)

def evaluate(root,model_dir,calibration,out):
    b=joblib.load(model_dir/"models.joblib")
    r=json.loads((calibration/"calibration.json").read_text())
    assert r["source_model_sha256"]==V9.sha(model_dir/"models.joblib")
    assert r["memory_models_sha256"]==V9.sha(calibration/"memory_models.joblib")
    assert r["test"]==list(TEST)
    models=joblib.load(calibration/"memory_models.joblib")
    d,c=read(root,TEST);assert c[:1219]==b["features"]
    common=common_scores(d,b);pred=d[V8.META].copy()
    out.mkdir(parents=True,exist_ok=True)
    res=dict(train=list(TRAIN),cal=list(CAL),test=list(TEST),source_run=r["source_run"],
        source_model_sha256=r["source_model_sha256"],calibration_sha256=V9.sha(calibration/"calibration.json"),
        arms={},memory_transport={})
    for arm in ARMS:
        m=models[arm];assert m["thresholds"]==r["arms"][arm]["thresholds"]
        scores={**common,"memory_leak":m["model"].predict_proba(P.matrix(d,m["features"]))[:,1]}
        z,p,state=metrics(d,scores,m["thresholds"]);res["arms"][arm]=z
        pred[arm+"_decision"]=state
        for h in HEADS:pred[arm+"_"+h+"_alarm"]=p[h]
        pred[arm+"_memory_score"]=scores["memory_leak"]
        pd.DataFrame(P.episode_detection(d,p["memory_leak"],"memory_leak")).to_csv(out/(arm+"_memory_episodes.csv"),index=False)
    for k in c[1219:]:pred[k]=d[k]
    valid=d.life_valid.eq(1).to_numpy();y=d.fault.eq("memory_leak").to_numpy()
    res["observation_coverage"]=dict(available=int(valid.sum()),missing=int((~valid).sum()),leak_missing=int((y&~valid).sum()))
    for seed in TEST:
        m=json.loads((root/str(seed)/"transport.json").read_text())
        res["memory_transport"][str(seed)]=m["memory_model"]
    pred.to_csv(out/"predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    (out/"calibration.json").write_text(json.dumps(r,indent=2))
    print("V10",json.dumps(res,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","train","evaluate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--input",type=Path)
    p.add_argument("--model",type=Path);p.add_argument("--calibration",type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="world":
        assert a.seed in TRAIN+CAL+TEST
        V8.generate(a.seed,a.out,profile(a.seed),memory_lifecycle=True)
    elif a.mode=="train":train(a.input,a.model,a.out)
    else:evaluate(a.input,a.model,a.calibration,a.out)
if __name__=="__main__":main()
