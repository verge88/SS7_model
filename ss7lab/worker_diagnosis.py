"""V5: third technical fault mechanism and paired independent watchdog study."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import incident_diagnosis as V3
from . import fault_diagnosis as P
from . import fault_diagnosis_health as V2
from . import incident_allocation as A
from . import detectors as D
from .simulator import simulate
TRAIN=(85001,85002,85003,85004)
CAL=(85101,85102)
TEST=(85201,85202,85203,85204)
CAUSES=V3.CAUSES+("worker_outage",)
HEADS=V3.ATTACKS+CAUSES+("any",)
assert len(set(TRAIN+CAL+TEST))==10

def generate(seed,out):
    d,_,m=simulate(seed,hours=6,profile="legacy",replay=True,node_processing=True,
        processing_telemetry=True,benign_processor_noise=True,technical_faults=True,
        independent_health=True,worker_faults=True)
    d,cols=P.prepare(d)
    old=[c for c in d if c.startswith("health_") and not c.startswith("health_worker_")]
    assert len(cols)==317 and len(old)==8
    groups=D.groups(d);extra={}
    for c in ("health_proc_busy_per_message","health_proc_queue_per_message"):
        oldmean=d[c].groupby(groups).transform(lambda s:s.shift(1).rolling(10,min_periods=5).median())
        extra[c+"_delta10"]=d[c]-oldmean
    d=pd.concat([d,pd.DataFrame(extra)],axis=1);cols+=old+list(extra)
    edges=pd.DataFrame(m.pop("health_edges"));edges=edges[edges.t>=D.WARM].copy();edges["seed"]=seed
    d=V3.augment(d,edges)
    cols+=[c for c in d if c.startswith("health_") and c not in cols and not c.startswith("health_worker_")]
    assert len(cols)==337
    worker=["health_worker_coverage","health_worker_success"]
    g=D.groups(d)
    d["health_worker_recent_failure"]=(1-d.health_worker_success).groupby(g).transform(lambda s:s.rolling(5,min_periods=3).mean())
    worker+=["health_worker_recent_failure"]
    cols+=worker
    assert len(cols)==340 and d.fault.eq("worker_outage").any()
    out.mkdir(parents=True,exist_ok=True)
    d[V2.META+cols].to_pickle(out/"data.pkl")
    (out/"columns.json").write_text(json.dumps(cols))
    edges.to_csv(out/"edges.csv",index=False)
    (out/"transport.json").write_text(json.dumps(m,indent=2))
    print("WORLD",seed,len(d),len(cols),d.groupby(["attack","fault"]).size().to_dict(),flush=True)

def decide(s,cut):
    p={h:s[h]>v for h,v in cut.items()}
    a=np.logical_or.reduce([p[h] for h in V3.ATTACKS]);f=np.logical_or.reduce([p[h] for h in CAUSES])
    state=np.where(a&f,3,np.where(a,2,np.where(f,1,np.where(p["any"],4,0))))
    return p,state,a

def evaluate(root,out):
    train,cols=P.load(root,TRAIN);cal,c=P.load(root,CAL);test,t=P.load(root,TEST)
    assert c==t==cols and len(cols)==340
    out.mkdir(parents=True,exist_ok=True)
    res=dict(splits=dict(train=TRAIN,cal=CAL,test=TEST),arms={},physical={},
             truth_order=["neither","fault_only","attack_only","both"],
             decision_order=["neither","fault_only","attack_only","both","unknown"])
    pred=test[V2.META].copy();saved={}
    for name,features in (("without_watchdog",cols[:337]),("with_watchdog",cols)):
        models={};cs={};ts={}
        for h in HEADS:
            model=V2.fit_any(train,features) if h=="any" else V3.fit_class(train,features,h) if h in V3.ATTACKS else P.fit(train,features,h)
            models[h]=model
            cs[h]=model.predict_proba(P.matrix(cal,features))[:,1]
            ts[h]=model.predict_proba(P.matrix(test,features))[:,1]
        cut,search=A.choose(cal,cs,{h:1. for h in HEADS},CAUSES)
        cp,cd,_=decide(cs,cut);p,state,a=decide(ts,cut)
        z=dict(features=len(features),thresholds=cut,search=search,
            cal_constraints=A.report_constraints(cal,cp,CAUSES),
            test_constraints=A.report_constraints(test,p,CAUSES),
            any_alert=P.confusion(V2.any_label(test),state!=0),
            attack_union=P.confusion(P.labels(test,"attack"),a),heads={})
        true=2*P.labels(test,"attack").astype(int)+test.fault.ne("none").to_numpy().astype(int)
        z["joint"]=pd.crosstab(true,state).reindex(index=range(4),columns=range(5),fill_value=0).to_numpy().tolist()
        for h in V3.ATTACKS+CAUSES:
            y=V3.target(test,h);info=A.episode_index(test,h);_,ids,end,total=info
            hit=end[p[h][end]&p[h][end-1]&p[h][end-2]]
            z["heads"][h]=dict(test=P.confusion(y,p[h]),episodes=total,detected=int(len(np.unique(ids[hit]))))
        ep=P.episode_detection(test,a,"attack")
        z["attack_episodes"]=dict(episodes=len(ep),detected=sum(x["detected"] for x in ep))
        res["arms"][name]=z
        saved[name]=dict(columns=features,models=models,thresholds=cut)
        pred[name+"_decision"]=state
        for h in HEADS:pred[name+"_"+h+"_score"]=ts[h]
    # Direct physical evidence; never used as proof of intent or in cause fusion.
    available=test.health_worker_coverage.ge(2/3-1e-10).to_numpy()
    alarm=available&test.health_worker_success.lt(.5).to_numpy()
    target=test.fault.eq("worker_outage").to_numpy()
    res["physical"]["worker_watchdog"]=dict(all=P.confusion(target,alarm),
        available=P.confusion(target[available],alarm[available]),unknown=int((~available).sum()),
        positive_unknown=int((target&~available).sum()))
    pred["worker_physical_alarm"]=alarm;pred["worker_available"]=available
    pred.to_csv(out/"predictions.csv",index=False)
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
