"""V11 frozen-model, paired-world memory lifetime stress test.
No training or threshold selection. All mechanisms are synthetic.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import hybrid_incidents as V8
from . import degradation_evidence as V9
from . import lifecycle_diagnosis as V10
from . import fault_diagnosis as P
from . import fault_diagnosis_health as V2
from . import incident_allocation as A
from . import incident_diagnosis as V3
from . import route_diagnosis as V7

TEST=(91201,91202,91203,91204,91205,91206)
CONDITIONS=("standard","long_tail")
ARMS=("base","lifecycle","combined")
SOURCE=dict(v8_run=47374831858,v8_artifact=15863566463,
    v9_run=47380905403,v9_artifact=15864100892,
    v10_run=47386761892,v10_artifact=15867733052)
assert not set(TEST)&set(V8.TRAIN+V8.CAL+V8.TEST+V9.TEST+V10.TRAIN+V10.CAL+V10.TEST)
META=V8.META

def profile(seed):
    return V8.PROFILES[TEST.index(seed)%3]

def augment_decision(p,state,evidence):
    # Physical evidence cannot change existing attack/technical attribution.
    combined={**p,"any":p["any"]|evidence}
    new=np.where((state==0)&evidence,4,state)
    assert np.array_equal(new[state!=0],state[state!=0])
    return combined,new

def metrics(d,p,state):
    a=np.logical_or.reduce([p[h] for h in V3.ATTACKS])
    y=V2.any_label(d);memory=d.fault.eq("memory_leak").to_numpy()
    truth=2*P.labels(d,"attack").astype(int)+d.fault.ne("none").to_numpy().astype(int)
    z=dict(any_alert=P.confusion(y,state!=0),attack_union=P.confusion(P.labels(d,"attack"),a),
        memory=P.confusion(memory,p["memory_leak"]),
        joint=pd.crosstab(truth,state).reindex(index=range(4),columns=range(5),fill_value=0).to_numpy().tolist(),
        constraints=A.report_constraints(d,p,V8.CAUSES),heads={},by_seed={},by_profile={})
    ep=P.episode_detection(d,a,"attack")
    z["attack_episodes"]=dict(episodes=len(ep),detected=sum(x["detected"] for x in ep))
    for h in V8.HEADS[:-1]:
        y_h,ids,end,total=A.episode_index(d,h)
        hit=end[p[h][end]&p[h][end-1]&p[h][end-2]]
        z["heads"][h]=dict(test=P.confusion(y_h,p[h]),episodes=total,
            detected=int(len(np.unique(ids[hit]))))
    for key,vals in (("seed",TEST),("profile",V8.PROFILES)):
        for v in vals:
            ix=d.seed.eq(v).to_numpy() if key=="seed" else d.seed.map(profile).eq(v).to_numpy()
            z["by_"+key][str(v)]=dict(any_alert=P.confusion(y[ix],(state!=0)[ix]),
                memory=P.confusion(memory[ix],p["memory_leak"][ix]))
    return z

def load_models(model_dir,mem_dir,evidence_dir):
    m8=model_dir/"models.joblib"
    m10=mem_dir/"memory_models.joblib"
    m9=evidence_dir/"evidence.joblib"
    r10=json.loads((mem_dir/"calibration.json").read_text())
    r9=json.loads((evidence_dir/"calibration.json").read_text())
    assert r10["source_run"]==SOURCE["v8_run"] and r10["source_artifact"]==SOURCE["v8_artifact"]
    assert r9["source"]["run"]==SOURCE["v8_run"] and r9["source"]["model_artifact"]==SOURCE["v8_artifact"]
    assert r10["train"]==list(V10.TRAIN) and r10["cal"]==list(V10.CAL) and r10["test"]==list(V10.TEST)
    assert r9["train"]==list(V9.TRAIN) and r9["cal"]==list(V9.CAL) and r9["test"]==list(V9.TEST)
    checks=dict(v8=V9.sha(m8),v9=V9.sha(m9),v10=V9.sha(m10),
        v9_calibration=V9.sha(evidence_dir/"calibration.json"),
        v10_calibration=V9.sha(mem_dir/"calibration.json"))
    assert checks["v8"]==r10["source_model_sha256"]==r9["source_model_sha256"]
    assert checks["v9"]==r9["evidence_sha256"]
    assert checks["v10"]==r10["memory_models_sha256"]
    b=joblib.load(m8);mem=joblib.load(m10);ev=joblib.load(m9)
    assert len(b["features"])==1219
    for arm in ("base","lifecycle"):
        assert mem[arm]["thresholds"]==r10["arms"][arm]["thresholds"]
    return b,mem,ev,r9["thresholds"]["pooled"],checks

def read(root,condition):
    ds=[];cols=None;transport={}
    for seed in TEST:
        p=root/("v11-world-"+condition+"-"+str(seed))
        d=pd.read_pickle(p/"data.pkl");c=json.loads((p/"columns.json").read_text())
        m=json.loads((p/"transport.json").read_text())
        assert d.seed.nunique()==1 and int(d.seed.iloc[0])==seed
        assert m["seed"]==seed and m["profile"]==profile(seed)
        assert m["memory_model"]["lifetime_profile"]==condition
        assert m["memory_model"]["long_allocations"]>0 if condition=="long_tail" else m["memory_model"]["long_allocations"]==0
        assert len(c)==1227 and not d.duplicated(["seed","nid","t"]).any()
        assert list(d.columns)==META+c
        if cols is None:cols=c
        assert c==cols
        ds.append(d)
        transport[str(seed)]=dict(background_digest=m["background_digest"],fault_episodes=m["fault_episodes"],
            memory=m["memory_model"],kie_wire_bytes=m["kie_wire_bytes"],probe_wire_bytes=m["probe_wire_bytes"],
            source_sha256={k:V9.sha(p/k) for k in ("data.pkl","columns.json","transport.json")})
    return pd.concat(ds,ignore_index=True),cols,transport

def evaluate(root,condition,model_dir,mem_dir,evidence_dir,out):
    b,mem,ev,cut,checks=load_models(model_dir,mem_dir,evidence_dir)
    d,cols,transport=read(root,condition)
    assert cols[:1219]==b["features"]==mem["base"]["features"]
    assert cols==mem["lifecycle"]["features"]
    common=V10.common_scores(d,b)
    out.mkdir(parents=True,exist_ok=True)
    res=dict(source=SOURCE,hashes=checks,test=list(TEST),condition=condition,rows=len(d),
        transport=transport,thresholds=dict(base=mem["base"]["thresholds"],
            lifecycle=mem["lifecycle"]["thresholds"],degradation=cut),arms={})
    pred=d[META].copy()
    for arm in ("base","lifecycle"):
        m=mem[arm];scores={**common,"memory_leak":m["model"].predict_proba(P.matrix(d,m["features"]))[:,1]}
        p,state,_=V7.decide(scores,m["thresholds"])
        res["arms"][arm]=metrics(d,p,state)
        pred[arm+"_decision"]=state
        for h in V8.HEADS:pred[arm+"_"+h+"_alarm"]=p[h]
        pred[arm+"_memory_score"]=scores["memory_leak"]
        pd.DataFrame(P.episode_detection(d,p["memory_leak"],"memory_leak")).to_csv(out/(arm+"_memory_episodes.csv"),index=False)
    # Frozen V9 pooled model, no extra threshold tuning. The prior budget
    # applied to a different CAL distribution and different base decisions.
    s=V9.score(d,ev,"pooled");alarm=s>cut
    p2,state2=augment_decision(p,state,alarm)
    res["arms"]["combined"]=metrics(d,p2,state2)
    res["degradation"],ep=V9.metrics(d,alarm,state2,p)
    new=(state==0)&alarm
    res["degradation"]["additional_unknown"]=int(new.sum())
    res["degradation"]["additional_true_incident"]=int((new&V2.any_label(d)).sum())
    res["degradation"]["additional_false_alerts"]=int((new&~V2.any_label(d)).sum())
    pred["combined_decision"]=state2;pred["combined_any_alarm"]=p2["any"]
    pred["degradation_score"]=s;pred["degradation_alarm"]=alarm
    pred["degradation_available"]=V9.available(d)
    for k in cols[1219:]:pred[k]=d[k]
    valid=d.life_valid.eq(1).to_numpy();memory=d.fault.eq("memory_leak").to_numpy()
    res["lifecycle_observation"]=dict(available=int(valid.sum()),missing=int((~valid).sum()),
        positive_missing=int((memory&~valid).sum()),
        nonleak_age120_above_1pct=int((~memory&valid&d.life_overdue120.gt(.01).to_numpy()).sum()))
    assert res["arms"]["combined"]["memory"]==res["arms"]["lifecycle"]["memory"]
    assert res["arms"]["combined"]["attack_union"]==res["arms"]["lifecycle"]["attack_union"]
    pd.DataFrame(ep).to_csv(out/"degradation_episodes.csv",index=False)
    pred.to_csv(out/"predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("CONDITION",condition,json.dumps(res,indent=2),flush=True)

def rates(z):
    m=z["memory"];a=z["any_alert"];e=z["heads"]["memory_leak"]
    return dict(memory_recall=m["tp"]/(m["tp"]+m["fn"]),
        memory_fpr=m["fp"]/(m["fp"]+m["tn"]),
        memory_episode_recall=e["detected"]/e["episodes"],
        any_recall=a["tp"]/(a["tp"]+a["fn"]),
        normal_fpr=a["fp"]/(a["fp"]+a["tn"]))

def aggregate(root,out):
    ds=[root/("v11-result-"+k) for k in CONDITIONS]
    reports=[json.loads((d/"summary.json").read_text()) for d in ds]
    for k in ("source","hashes","test","rows","thresholds"):assert reports[0][k]==reports[1][k],k
    ps=[pd.read_csv(d/"predictions.csv") for d in ds]
    pd.testing.assert_frame_equal(ps[0][META],ps[1][META],check_exact=True)
    for seed in TEST:
        s=str(seed)
        for k in ("background_digest","fault_episodes"):
            assert reports[0]["transport"][s][k]==reports[1]["transport"][s][k],(s,k)
    summary=dict(test=list(TEST),source=SOURCE,hashes=reports[0]["hashes"],thresholds=reports[0]["thresholds"],
        conditions=dict(zip(CONDITIONS,reports)),paired_delta={})
    for arm in ARMS:
        a,b=[rates(r["arms"][arm]) for r in reports]
        summary["paired_delta"][arm]={k:b[k]-a[k] for k in a}
    out.mkdir(parents=True,exist_ok=True)
    for condition,p in zip(CONDITIONS,ps):p.to_csv(out/(condition+"_predictions.csv"),index=False)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    # Compact log includes all performance measures but not the bulky schedules.
    compact=dict(test=list(TEST),paired_delta=summary["paired_delta"],conditions={})
    for condition,r in zip(CONDITIONS,reports):
        compact["conditions"][condition]=dict(arms={k:dict(rates=rates(v),any_alert=v["any_alert"],
            memory=v["memory"],memory_episodes=v["heads"]["memory_leak"],
            attack_episodes=v["attack_episodes"],joint=v["joint"],
            violations={a:b for a,b in v["constraints"].items() if b["false_alerts"]>b["limit"]})
            for k,v in r["arms"].items()},degradation=r["degradation"],
            lifecycle_observation=r["lifecycle_observation"],
            long_allocations=sum(m["memory"]["long_allocations"] for m in r["transport"].values()))
    print("V11",json.dumps(compact,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","evaluate","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=CONDITIONS)
    p.add_argument("--input",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",type=Path);p.add_argument("--memory",type=Path);p.add_argument("--evidence",type=Path)
    a=p.parse_args()
    if a.mode=="world":
        assert a.seed in TEST and a.condition in CONDITIONS
        V8.generate(a.seed,a.out,profile(a.seed),memory_lifecycle=True,memory_lifetime_profile=a.condition)
    elif a.mode=="evaluate":evaluate(a.input,a.condition,a.model,a.memory,a.evidence,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
