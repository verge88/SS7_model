"""V7: route-table omissions and paired policy-observation ablation."""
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
TRAIN=(87001,87002,87003,87004)
CAL=(87101,87102)
TEST=(87201,87202,87203,87204)
CAUSES=V3.CAUSES+("worker_outage","memory_leak","route_fault")
HEADS=V3.ATTACKS+CAUSES+("any",)
assert len(set(TRAIN+CAL+TEST))==10

def generate(seed,out):
    d,_,m=simulate(seed,hours=6,profile="legacy",replay=True,node_processing=True,
        processing_telemetry=True,benign_processor_noise=True,technical_faults=True,
        independent_health=True,worker_faults=True,memory_faults=True,route_faults=True)
    d,cols=P.prepare(d)
    old=[c for c in d if c.startswith("health_") and not c.startswith(("health_worker_","health_mem_","health_route_"))]
    assert len(cols)==317 and len(old)==8
    groups=D.groups(d);extra={}
    for c in ("health_proc_busy_per_message","health_proc_queue_per_message"):
        oldmean=d[c].groupby(groups).transform(lambda s:s.shift(1).rolling(10,min_periods=5).median())
        extra[c+"_delta10"]=d[c]-oldmean
    d=pd.concat([d,pd.DataFrame(extra)],axis=1);cols+=old+list(extra)
    edges=pd.DataFrame(m.pop("health_edges"));edges=edges[edges.t>=D.WARM].copy();edges["seed"]=seed
    d=V3.augment(d,edges)
    cols+=[c for c in d if c.startswith("health_") and c not in cols and not c.startswith(("health_worker_","health_mem_","health_route_"))]
    assert len(cols)==337
    worker=["health_worker_coverage","health_worker_success"]
    g=D.groups(d)
    d["health_worker_recent_failure"]=(1-d.health_worker_success).groupby(g).transform(lambda s:s.rolling(5,min_periods=3).mean())
    worker+=["health_worker_recent_failure"]
    cols+=worker
    assert len(cols)==340 and d.fault.eq("worker_outage").any()
    mem=["health_mem_valid","health_mem_pressure","health_mem_reject_ratio"]
    g=D.groups(d)
    pressure=d.health_mem_pressure
    for window in (5,15,30):
        past=pressure.groupby(g).transform(lambda s:s.shift(1).rolling(window,min_periods=max(3,window//2)).median())
        col="health_mem_delta"+str(window)
        d[col]=pressure-past;mem.append(col)
    d["health_mem_recent_reject"]=d.health_mem_reject_ratio.groupby(g).transform(lambda s:s.rolling(5,min_periods=3).mean())
    mem.append("health_mem_recent_reject")
    cols+=mem
    assert len(cols)==347 and d.fault.eq("memory_leak").any()
    route=["health_route_audit_coverage","health_route_mismatch","health_route_authorized_withdrawal",
           "health_route_stats_valid","health_route_lookup_log","health_route_reject_ratio"]
    g=D.groups(d)
    for k in ("mismatch","reject_ratio"):
        c="health_route_recent_"+k
        d[c]=d["health_route_"+k].groupby(g).transform(lambda s:s.rolling(5,min_periods=3).mean())
        route.append(c)
    cols+=route
    assert len(cols)==355 and d.fault.eq("route_fault").any()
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

def evaluate(root,out,arm=None):
    train,cols=P.load(root,TRAIN);cal,c=P.load(root,CAL);test,t=P.load(root,TEST)
    assert c==t==cols and len(cols)==355
    out.mkdir(parents=True,exist_ok=True)
    res=dict(splits=dict(train=TRAIN,cal=CAL,test=TEST),arms={},physical={},
             truth_order=["neither","fault_only","attack_only","both"],
             decision_order=["neither","fault_only","attack_only","both","unknown"])
    pred=test[V2.META].copy();saved={}
    for name,features in (("without_route",cols[:347]),("with_route",cols)):
        if arm is not None and name!=arm:continue
        print("ARM",name,"FEATURES",len(features),flush=True)
        models={};cs={};ts={}
        for h in HEADS:
            print("FIT",name,h,flush=True)
            model=V2.fit_any(train,features) if h=="any" else V3.fit_class(train,features,h) if h in V3.ATTACKS else P.fit(train,features,h)
            models[h]=model
            cs[h]=model.predict_proba(P.matrix(cal,features))[:,1]
            ts[h]=model.predict_proba(P.matrix(test,features))[:,1]
        print("CALIBRATE",name,flush=True)
        cut,search=A.choose(cal,cs,{h:1. for h in HEADS},CAUSES)
        print("EVALUATE",name,flush=True)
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
    # Physical pressure is not proof of leakage or intent.
    av=test.health_mem_valid.eq(1).to_numpy()&np.isfinite(test.health_mem_pressure.to_numpy())
    high=av&test.health_mem_pressure.ge(.9).to_numpy()
    rejected=av&test.health_mem_reject_ratio.gt(0.).to_numpy()
    y=test.fault.eq("memory_leak").to_numpy()
    res["physical"]["memory_pressure"]=dict(high_pressure_by_scheduled_leak=P.confusion(y,high),
        observed_rejections_by_scheduled_leak=P.confusion(y,rejected),
        available=int(av.sum()),unknown=int((~av).sum()))
    res["memory_transport"]={}
    for seed in TRAIN+CAL+TEST:
        m=json.loads((root/str(seed)/"transport.json").read_text())
        res["memory_transport"][str(seed)]=m["memory_model"]
    pred["memory_available"]=av;pred["memory_high_pressure"]=high
    pred["memory_rejection_observed"]=rejected
    pred["memory_pressure"]=test.health_mem_pressure
    pred["memory_reject_ratio"]=test.health_mem_reject_ratio
    # Audit is evidence of mismatch, not evidence of accidental intent.
    eligible=test.role.isin(["STP","IGW"]).to_numpy()
    av=test.health_route_audit_coverage.gt(0.).to_numpy()&eligible
    mismatch=av&test.health_route_mismatch.gt(0.).to_numpy()
    y=test.fault.eq("route_fault").to_numpy()
    res["physical"]["route_audit"]=dict(all_eligible=P.confusion(y[eligible],mismatch[eligible]),
        observed=P.confusion(y[av],mismatch[av]),unknown=int((eligible&~av).sum()),
        positive_unknown=int((y&~av).sum()))
    res["route_transport"]={}
    for seed in TRAIN+CAL+TEST:
        m=json.loads((root/str(seed)/"transport.json").read_text())
        res["route_transport"][str(seed)]=m["route_model"]
    pred["route_audit_available"]=av;pred["route_mismatch_observed"]=mismatch
    pred["route_reject_ratio"]=test.health_route_reject_ratio
    pred.to_csv(out/"predictions.csv",index=False)
    joblib.dump(saved,out/"models.joblib",compress=2)
    (out/"summary.json").write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int)
    p.add_argument("--input",type=Path,default=Path("worlds"));p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=("without_route","with_route"))
    a=p.parse_args()
    if a.seed is None:evaluate(a.input,a.out,a.arm)
    else:
        assert a.seed in TRAIN+CAL+TEST
        generate(a.seed,a.out)
if __name__=="__main__":main()
