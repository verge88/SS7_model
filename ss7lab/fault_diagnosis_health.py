"""Fresh, paired feature ablation for differential diagnosis.
Pilot v1 test worlds are never reused for fitting or calibration.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from . import fault_diagnosis as P
from . import detectors as D
from .simulator import simulate

TRAIN=(82001,82002,82003,82004)
CAL=(82101,82102)
TEST=(82201,82202,82203,82204)
HEADS=P.HEADS+("any",)
META=["seed","nid","t","role","attack","episode","fault","fault_episode"]

def generate(seed,out):
    d,_,m=simulate(seed,hours=6,profile="legacy",replay=True,node_processing=True,
        processing_telemetry=True,benign_processor_noise=True,technical_faults=True,independent_health=True)
    d,cols=P.prepare(d)
    h=[c for c in d if c.startswith("health_")]
    assert len(h)==8 and len(cols)==317
    g=D.groups(d)
    extra={}
    for c in ("health_proc_busy_per_message","health_proc_queue_per_message"):
        old=d[c].groupby(g).transform(lambda s:s.shift(1).rolling(10,min_periods=5).median())
        extra[c+"_delta10"]=d[c]-old
    d=pd.concat([d,pd.DataFrame(extra)],axis=1);cols+=h+list(extra)
    out.mkdir(parents=True,exist_ok=True)
    d[META+cols].to_pickle(out/"data.pkl")
    (out/"columns.json").write_text(json.dumps(cols))
    edges=pd.DataFrame(m.pop("health_edges"))
    edges=edges[edges.t>=D.WARM].copy();edges["seed"]=seed
    edges.to_csv(out/"edges.csv",index=False)
    (out/"transport.json").write_text(json.dumps(m,indent=2))
    print("WORLD",seed,len(d),len(cols),len(edges),m["probe_wire_bytes"],flush=True)

def any_label(d):
    return d.attack.ne("normal").to_numpy()|d.fault.ne("none").to_numpy()

def fit_any(d,cols):
    y=any_label(d);w=np.ones(len(d))
    ids=d.seed.astype(str)+":"+d.episode.astype(str)+":"+d.fault_episode.astype(str)
    cnt=ids[y].value_counts();w[y]=1/ids[y].map(cnt).to_numpy()
    for k in (False,True):w[y==k]*=len(y)/(2*w[y==k].sum())
    est=HistGradientBoostingClassifier(max_iter=90,learning_rate=.07,max_leaf_nodes=15,
        min_samples_leaf=40,l2_regularization=9,early_stopping=False,random_state=42)
    est.fit(P.matrix(d,cols),y,sample_weight=w)
    return est

def evaluate(root,out):
    train,cols=P.load(root,TRAIN);cal,c=P.load(root,CAL);test,t=P.load(root,TEST)
    assert c==t==cols
    out.mkdir(parents=True,exist_ok=True)
    res=dict(splits=dict(train=TRAIN,cal=CAL,test=TEST),arms={},edge={},overhead={})
    predictions=test[META].copy();models={}
    for arm,features in (("kie_only",[c for c in cols if not c.startswith("health_")]),("kie_health",cols)):
        z={};pred={};models[arm]={}
        for head in HEADS:
            if head=="any":
                model=fit_any(train,features);cy=any_label(cal);ty=any_label(test)
            else:
                model=P.fit(train,features,head);cy=P.labels(cal,head);ty=P.labels(test,head)
            cs=model.predict_proba(P.matrix(cal,features))[:,1]
            if head=="any":th=max(P.cut(cs[(cal.seed.to_numpy()==s)&~cy]) for s in CAL)
            else:th=P.threshold(cal,cs,head)
            ts=model.predict_proba(P.matrix(test,features))[:,1];p=ts>th
            pred[head]=p;models[arm][head]=(model,th)
            z[head]=dict(threshold=th,cal=P.confusion(cy,cs>th),test=P.confusion(ty,p))
            if head!="any":
                ep=P.episode_detection(test,p,head)
                z[head].update(episodes=len(ep),detected=sum(x["detected"] for x in ep))
                pd.DataFrame(ep).to_csv(out/(arm+"_"+head+"_episodes.csv"),index=False)
            predictions[arm+"_"+head+"_score"]=ts
            predictions[arm+"_"+head+"_alarm"]=p
        a=pred["attack"];f=pred["link_failure"]|pred["processor_fault"]
        # Class-specific evidence may raise an alert independently of any-head.
        # Unknown = generic alert without classified cause; not normal.
        decision=np.where(a&f,3,np.where(a,2,np.where(f,1,np.where(pred["any"],4,0))))
        actual=2*test.attack.ne("normal").to_numpy().astype(int)+test.fault.ne("none").to_numpy().astype(int)
        table=pd.crosstab(actual,decision).reindex(index=range(4),columns=range(5),fill_value=0)
        res["arms"][arm]=dict(features=len(features),heads=z,joint=table.to_numpy().tolist(),
            any_alert=P.confusion(any_label(test),decision!=0),
            unknown_by_truth=[int(((actual==k)&(decision==4)).sum()) for k in range(4)])
        predictions[arm+"_decision"]=decision
    res["truth_order"]=["neither","fault_only","attack_only","both"]
    res["decision_order"]=res["truth_order"]+["unknown"]
    edges=pd.concat([pd.read_csv(root/str(s)/"edges.csv") for s in TEST],ignore_index=True)
    y=edges.failed.to_numpy(bool);p=edges.alarm.to_numpy(bool);a=edges.available.to_numpy(bool)
    res["edge"]=dict(all=P.confusion(y,p),available=P.confusion(y[a],p[a]),
        unavailable=int((~a).sum()),failed_unavailable=int((y&~a).sum()))
    for s in TRAIN+CAL+TEST:
        m=json.loads((root/str(s)/"transport.json").read_text())
        res["overhead"][str(s)]={k:m[k] for k in ("probe_wire_bytes","probe_max_util","kie_wire_bytes","max_total_util_including_probes")}
    edges.to_csv(out/"edge_predictions.csv",index=False)
    predictions.to_csv(out/"predictions.csv",index=False)
    joblib.dump(dict(columns=cols,models=models),out/"models.joblib",compress=2)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int)
    p.add_argument("--input",type=Path,default=Path("worlds"));p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.seed is None:evaluate(a.input,a.out)
    else:
        assert a.seed in TRAIN+CAL+TEST
        generate(a.seed,a.out)
if __name__=="__main__":main()
