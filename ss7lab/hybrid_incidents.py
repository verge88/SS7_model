"""V8: reuse the thesis feature pipeline and multiclass/role hybrid.
Offline synthetic worlds; fault labels are never input features.
"""
import argparse,json,hashlib,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from . import ml_baseline_benchmark as B
from . import irsf_development as Q
from . import hybrid_cascade_benchmark as C
from . import fault_diagnosis as P
from . import fault_diagnosis_health as V2
from . import incident_diagnosis as V3
from . import incident_allocation as A
from . import route_diagnosis as V7
from . import detectors as D
from .simulator import simulate

TRAIN=(88001,88002,88003,88004,88005,88006)
CAL=(88101,88102,88103)
TEST=(88201,88202,88203,88204,88205,88206)
PROFILES=("moderate","busy","peak")
CAUSES=V7.CAUSES
HEADS=V3.ATTACKS+CAUSES+("any",)
ROLES=("SP","STP","SCP","IGW")
META=V2.META
assert len(set(TRAIN+CAL+TEST))==15

def profile(seed):
    for group in (TRAIN,CAL,TEST):
        if seed in group:return PROFILES[group.index(seed)%3]
    raise ValueError(seed)

def health_features(d,edges):
    # Reuse V7 definitions of the 38 external-observer quantities.
    h=[c for c in d if c.startswith("health_")]
    assert len(h)==19,len(h) # 8 base + 2 worker + 3 memory + 6 route
    g=D.groups(d);extra={}
    for c in ("health_proc_busy_per_message","health_proc_queue_per_message"):
        old=d[c].groupby(g).transform(lambda s:s.shift(1).rolling(10,min_periods=5).median())
        extra[c+"_delta10"]=d[c]-old
    d=pd.concat([d,pd.DataFrame(extra)],axis=1)
    d=V3.augment(d,edges)
    g=D.groups(d)
    d["health_worker_recent_failure"]=(1-d.health_worker_success).groupby(g).transform(lambda s:s.rolling(5,min_periods=3).mean())
    pressure=d.health_mem_pressure
    for w in (5,15,30):
        past=pressure.groupby(g).transform(lambda s:s.shift(1).rolling(w,min_periods=max(3,w//2)).median())
        d["health_mem_delta"+str(w)]=pressure-past
    d["health_mem_recent_reject"]=d.health_mem_reject_ratio.groupby(g).transform(lambda s:s.rolling(5,min_periods=3).mean())
    for k in ("mismatch","reject_ratio"):
        d["health_route_recent_"+k]=d["health_route_"+k].groupby(g).transform(lambda s:s.rolling(5,min_periods=3).mean())
    h=[c for c in d if c.startswith("health_")]
    assert len(h)==38,len(h)
    return d,h

def generate(seed,out,profile_name=None,memory_lifecycle=False,memory_lifetime_profile="standard",save_edges=False,report_freeze=False,report_freeze_mode="full",service_policy=False,service_policy_faults=False,report_mixed=False,hours=6):
    profile_name=profile(seed) if profile_name is None else profile_name
    raw,_,m=simulate(seed,hours=hours,profile=profile_name,replay=True,node_processing=True,
        processing_telemetry=True,benign_processor_noise=True,technical_faults=True,
        independent_health=True,worker_faults=True,memory_faults=True,route_faults=True,memory_lifecycle=memory_lifecycle,memory_lifetime_profile=memory_lifetime_profile,report_freeze=report_freeze,report_freeze_mode=report_freeze_mode,service_policy=service_policy,service_policy_faults=service_policy_faults,report_mixed=report_mixed)
    # Exact original feature extraction, not a reconstruction of column names.
    # Remove privileged local/tap columns before transformation.
    raw=raw.drop(columns=[c for c in raw if c.startswith(("local_","tap_"))])
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/f"world-{seed}";p.mkdir()
        raw.to_pickle(p/"observed.pkl");del raw
        d=Q.load(Path(tmp),seed)
    full=B.full_columns(d)
    assert len(full)==1181,(seed,len(full))
    assert not set(full)&set(META+["mode","severity"])
    assert not any(c.startswith(("health_","local_","tap_","fault_","audit","exposure")) for c in full)
    edges=pd.DataFrame(m.pop("health_edges"));edges=edges[edges.t>=D.WARM].copy();edges["seed"]=seed
    d,h=health_features(d,edges)
    assert not set(full)&set(h)
    cols=full+h
    assert len(cols)==1219
    if memory_lifecycle:
        life=["life_valid","life_live","life_overdue60","life_overdue120","life_count_log"]
        g=D.groups(d)
        for k,w in (("overdue60",5),("overdue120",5),("overdue120",15)):
            c="life_"+k+"_mean"+str(w)
            d[c]=d["life_"+k].groupby(g).transform(lambda s:s.rolling(w,min_periods=max(3,w//2)).mean())
            life.append(c)
        cols+=life
        assert len(cols)==1227
    out.mkdir(parents=True,exist_ok=True)
    # Persist float32 only for permitted feature columns.
    feature=pd.DataFrame(P.matrix(d,cols),columns=cols,index=d.index)
    pd.concat([d[META],feature],axis=1).to_pickle(out/"data.pkl")
    (out/"columns.json").write_text(json.dumps(cols))
    if save_edges:edges.to_csv(out/"edges.csv",index=False)
    if service_policy:
        audit=pd.DataFrame(m.pop("service_policy_rows"))
        audit=audit[audit.t>=D.WARM].copy();audit["seed"]=seed
        audit.to_csv(out/"service_policy.csv",index=False)
    (out/"transport.json").write_text(json.dumps(m,indent=2))
    print("WORLD",seed,profile_name,len(d),len(full),len(h),flush=True)

def read(root,seeds):
    d,c=P.load(root,seeds)
    assert len(c)==1219
    assert not d.duplicated(["seed","nid","t"]).any()
    return d,c

def sample(d):
    # Keep every abnormal training row, including competing technical causes.
    ids=[]
    for seed in TRAIN:
        m=d.seed.eq(seed).to_numpy();ab=V2.any_label(d)
        pos=np.flatnonzero(m&ab);neg=np.flatnonzero(m&~ab)
        rng=np.random.default_rng(np.random.SeedSequence([seed,880100]))
        ids.extend(np.union1d(pos,rng.choice(neg,min(2500,len(neg)),replace=False)))
    return d.iloc[np.sort(ids)].reset_index(drop=True)

def fit_main(d,features):
    y=np.array([B.LABELS.index(a) for a in d.attack],int)
    w=np.ones(len(d));p=y>0
    uid=d.seed.astype(str)+":"+d.episode.astype(str)
    cnt=uid[p].value_counts();w[p]=1/uid[p].map(cnt).to_numpy()
    # Original multiclass HGB and TRAIN-only median imputation.
    return C.fit_one(P.matrix(d,features),y,w,features,C.hgb())

def main_scores(d,b):
    v=b["model"].predict_proba(b["imputer"].transform(P.matrix(d,b["columns"])))
    assert list(b["model"].classes_)==list(range(len(B.LABELS)))
    return {h:v[:,i].astype(float) for i,h in enumerate(B.LABELS) if i}

def fit_roles(d,full):
    # Same report-only selector as thesis hybrid; external health excluded.
    sk=C.specialist(full)
    assert sk and not any(k.startswith(("health_","peer_","kie_","zone_")) for k in sk)
    models={}
    fresh=d.kie_received.eq(1)&d.kie_age.eq(0)
    for role in ROLES:
        q=d[fresh&d.role.eq(role)]
        y=q.attack.eq("compromise").to_numpy(int);p=y>0
        assert p.any() and (~p).any()
        w=np.ones(len(q));uid=q.seed.astype(str)+":"+q.episode.astype(str)
        cnt=uid[p].value_counts();w[p]=1/uid[p].map(cnt).to_numpy()
        models[role]=C.fit_one(P.matrix(q,sk),y,w,sk,C.hgb())
    return models

def score_roles(d,models):
    return C.role_score(d,models)

def metrics(d,scores,cuts):
    p,state,a=V7.decide(scores,cuts)
    actual=2*P.labels(d,"attack").astype(int)+d.fault.ne("none").to_numpy().astype(int)
    res=dict(any_alert=P.confusion(V2.any_label(d),state!=0),
        attack_union=P.confusion(P.labels(d,"attack"),a),
        joint=pd.crosstab(actual,state).reindex(index=range(4),columns=range(5),fill_value=0).to_numpy().tolist(),
        constraints=A.report_constraints(d,p,CAUSES),heads={})
    ep=P.episode_detection(d,a,"attack")
    res["attack_episodes"]=dict(episodes=len(ep),detected=sum(x["detected"] for x in ep))
    for h in HEADS[:-1]:
        info=A.episode_index(d,h);y,ids,end,total=info
        hit=end[p[h][end]&p[h][end-1]&p[h][end-2]]
        res["heads"][h]=dict(test=P.confusion(y,p[h]),episodes=total,detected=int(len(np.unique(ids[hit]))))
    res["by_profile"]={}
    for name in PROFILES:
        ix=d.seed.map(profile).eq(name).to_numpy()
        res["by_profile"][name]=P.confusion(V2.any_label(d)[ix],(state!=0)[ix])
    res["by_seed"]={}
    for seed in sorted(d.seed.unique()):
        ix=d.seed.eq(seed).to_numpy()
        res["by_seed"][str(seed)]=P.confusion(V2.any_label(d)[ix],(state!=0)[ix])
    return res,p,state

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def evaluate(root,out,arm):
    train,cols=read(root,TRAIN);train=sample(train)
    cal,c=read(root,CAL);test,t=read(root,TEST)
    assert cols==c==t
    full=cols[:1181];features=full if arm=="kie" else cols
    out.mkdir(parents=True,exist_ok=True)
    print("FIT MULTICLASS",arm,len(train),len(features),flush=True)
    main=fit_main(train,features)
    print("FIT ROLES",arm,flush=True)
    roles=fit_roles(train,full)
    cs=main_scores(cal,main);ts=main_scores(test,main)
    cp=score_roles(cal,roles);tp=score_roles(test,roles)
    models={}
    for h in CAUSES+("any",):
        print("FIT",arm,h,flush=True)
        model=V2.fit_any(train,features) if h=="any" else P.fit(train,features,h)
        models[h]=model
        cs[h]=model.predict_proba(P.matrix(cal,features))[:,1]
        ts[h]=model.predict_proba(P.matrix(test,features))[:,1]
    result=dict(train=list(TRAIN),cal=list(CAL),test=list(TEST),
        profiles={str(s):profile(s) for s in TRAIN+CAL+TEST},train_rows=len(train),
        feature_count=len(features),specialist_count=len(C.specialist(full)),arms={},source={})
    for s in TRAIN+CAL+TEST:
        result["source"][str(s)]={k:sha(root/str(s)/k) for k in ("data.pkl","columns.json","transport.json")}
    pred=test[META].copy();pred["specialist_score"]=tp
    cuts_saved={}
    for variant in ("main","hybrid"):
        name=arm+"_"+variant
        a={**cs};b={**ts}
        if variant=="hybrid":
            a["compromise"]=np.maximum(a["compromise"],cp)
            b["compromise"]=np.maximum(b["compromise"],tp)
        cuts,search=A.choose(cal,a,{h:1. for h in HEADS},CAUSES)
        cuts_saved[variant]=cuts
        z,p,state=metrics(test,b,cuts)
        z["calibration"]=metrics(cal,a,cuts)[0];z["thresholds"]=cuts;z["search"]=search
        result["arms"][name]=z
        pred[name+"_decision"]=state
        for h in HEADS:pred[name+"_"+h+"_score"]=b[h]
    # Prefix specialist results because role fit should be reproducible but
    # aggregate only requires exact equality of common metadata.
    pred.rename(columns={"specialist_score":arm+"_specialist_score"},inplace=True)
    pred.to_csv(out/"predictions.csv",index=False)
    joblib.dump(dict(features=features,main=main,roles=roles,technical=models,thresholds=cuts_saved),out/"models.joblib",compress=2)
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    print("ARM_RESULT",json.dumps(result,indent=2),flush=True)

def aggregate(root,out):
    dirs=[root/("v8-"+a) for a in ("kie","health")]
    r=[json.loads((d/"summary.json").read_text()) for d in dirs]
    for k in ("train","cal","test","profiles","train_rows","source","specialist_count"):
        assert r[0][k]==r[1][k],k
    assert [z["feature_count"] for z in r]==[1181,1219]
    d=[pd.read_csv(x/"predictions.csv") for x in dirs]
    pd.testing.assert_frame_equal(d[0][META],d[1][META],check_exact=True)
    summary={k:v for k,v in r[0].items() if k not in ("feature_count","arms")}
    summary["feature_counts"]={"kie":1181,"health":1219}
    summary["arms"]={**r[0]["arms"],**r[1]["arms"]}
    out.mkdir(parents=True,exist_ok=True)
    pd.concat([d[0],d[1].drop(columns=META)],axis=1).to_csv(out/"predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print("V8",json.dumps(summary,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","fit","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--arm",choices=("kie","health"))
    p.add_argument("--input",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="world":generate(a.seed,a.out)
    elif a.mode=="fit":evaluate(a.input,a.out,a.arm)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
