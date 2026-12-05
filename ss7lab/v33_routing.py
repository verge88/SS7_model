"""V33: branch-selective residual cascade.

Frozen original classifier weights, scores and independent observers.
No V22 data used for fitting/calibration. Offline abstract simulation.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from . import hybrid_incidents as V8
from . import robust_incidents as V12
from . import final_calibration as V20
from . import operational_validation as V21
from . import long_horizon as V22
from . import degradation_evidence as V9
from . import link_evidence as V13
from . import fault_diagnosis as P
from . import fault_diagnosis_health as V2
from . import incident_diagnosis as V3
from . import detectors as D
from . import temporal_fusion as REF
from . import v24_refinement as V24
from . import v25_role_calibration as V25
from . import v26_technical as V26
from . import v27_fault_calibration as V27
from . import v28_technical_correlation as V28
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from . import v29_hierarchy as V29
from . import v30_hypotheses as V30
from . import v31_hierarchy as V31
from . import v32_cascade as V32
from .network import Topology

TRAIN=()
CAL=tuple(range(121101,121125))
TEST=tuple(range(121201,121213))
CONDITIONS=V22.CONDITIONS
ARMS=("flat","parallel","hierarchical")
STRUCTURES=("separate","joint")
CAPACITIES=(180,450)
DEV=V32.CAL
assert not set(CAL+TEST)&set(V32.CAL+V32.TEST)
assert not set(CAL+TEST)&set(V31.CAL+V31.TEST)
assert not set(CAL+TEST)&set(V30.CAL+V30.TEST)
UPPERS=("linear","nonlinear")
SKIPS=("scores","skip")
assert not set(CAL+TEST)&set(V29.CAL+V29.TEST)
INPUTS=("all","observed")
BUDGETS=("matched","strict")
FIT_SEEDS=V26.TRAIN
assert not set(CAL+TEST)&set(V28.CAL+V28.TEST+FIT_SEEDS)
TYPED=("service_config_fault","report_freeze","link_failure")
assert not set(CAL+TEST)&set(V27.CAL+V27.TEST)
CHANNELS=("fault","link_failure","service_config_fault","report_freeze")
HORIZONS=(0,1,2,3,5)
assert not set(CAL+TEST)&set(V26.TRAIN+V26.CAL+V26.TEST)
SPECIALISTS=("fault","link_failure","service_config_fault","report_freeze","any")
assert not set(TRAIN+CAL+TEST)&set(V24.TRAIN+V24.CAL+V24.TEST+V25.CAL+V25.TEST)
assert not set(TRAIN+CAL+TEST)&set(REF.TRAIN+REF.CAL+REF.TEST)
META=V8.META
POLICIES=V21.POLICIES
SOURCE=V22.SOURCE
assert not set(TRAIN+CAL+TEST)&set(V12.TRAIN+V12.CAL+V12.TEST+V20.CAL+V20.TEST+V22.TEST)
assert len(set(TRAIN+CAL+TEST))==36

def split(s):
    if s in TRAIN:return "train"
    if s in CAL:return "cal"
    if s in TEST:return "test"
    raise ValueError(s)
def index(s):return {"train":TRAIN,"cal":CAL,"test":TEST}[split(s)].index(s)
def duration(s):return 24
def profile(s):return V8.PROFILES[index(s)%3]
def lifetime(s):return "standard" if index(s)%6<3 else "long_tail"
def condition_for(s):return CONDITIONS[index(s)//(12 if s in CAL else 6)]
def specs(seeds):return [(s,condition_for(s)) for s in seeds]
def world(s,c,out):
    assert c in CONDITIONS
    if split(s)!="test":assert c==condition_for(s)
    mix=c=="combined"
    V8.generate(s,out,profile(s),memory_lifecycle=True,memory_lifetime_profile=lifetime(s),
        save_edges=True,report_freeze=mix,report_freeze_mode="partial" if mix else "full",
        report_mixed=mix,service_policy=True,service_policy_faults=mix,hours=24)

def read(root,seed,condition):
    d=pd.read_pickle(root/"data.pkl").sort_values(["seed","nid","t"]).reset_index(drop=True)
    c=json.loads((root/"columns.json").read_text())
    m=json.loads((root/"transport.json").read_text())
    a=pd.read_csv(root/"service_policy.csv");e=pd.read_csv(root/"edges.csv")
    assert len(c)==1227 and list(d.columns)==META+c
    assert d.seed.nunique()==1 and int(d.seed.iloc[0])==seed
    assert not d.duplicated(["seed","nid","t"]).any()
    assert m["seed"]==seed and m["profile"]==profile(seed) and m["hours"]==duration(seed)
    assert m["memory_model"]["lifetime_profile"]==lifetime(seed)
    n=duration(seed)*120
    assert set(d.t.unique())==set(range(D.WARM,n))
    assert d.groupby("nid").size().eq(n-D.WARM).all()
    a=d[["seed","nid","t"]].merge(a,on=["seed","nid","t"],validate="one_to_one",how="left",sort=False)
    assert len(a)==len(d) and a.observed.notna().all()
    V13.validate_edges(e)
    y=d.fault.eq("report_freeze");z=d.fault.eq("service_config_fault")
    mix=y&d.attack.eq("compromise")
    assert d.loc[d.attack.ne("normal"),"episode"].nunique()==56
    if condition=="combined":
        assert d.loc[y,"fault_episode"].nunique()==12
        assert d.loc[mix,"fault_episode"].nunique()==4 and int(mix.sum())==48
        assert d.loc[y&~mix,"attack"].eq("normal").all()
        assert d.loc[y&~mix,"fault_episode"].nunique()==8
        assert d.loc[z,"fault_episode"].nunique()==8 and d.loc[z,"attack"].eq("normal").all()
        assert m["report_cache"]["frozen_snapshots"]==int(y.sum())
    else:assert not y.any() and not z.any()
    return d,c,m,a,e


def augment(d,f):
    """Past-only derivatives and upper-envelope features; isolated per node."""
    g=[d.seed,d.nid]
    extra={}
    for col in ["score_"+h for h in (*V8.HEADS,"exposure","report")]:
        z=f[col]; gg=z.groupby(g,sort=False)
        extra[col+"_delta1"]=z-gg.shift(1)
        extra[col+"_delta3"]=z-gg.shift(3)
        for k in (3,10):
            extra[col+"_max"+str(k)]=gg.transform(lambda a:a.rolling(k,min_periods=max(2,k//2)).max())
            extra[col+"_std"+str(k)]=gg.transform(lambda a:a.rolling(k,min_periods=max(2,k//2)).std(ddof=0))
    return pd.concat([f,pd.DataFrame(extra,index=f.index)],axis=1).astype(np.float32)

def features(d,scores,es,report,a,policy):
    """Causal stacking: frozen head scores, current external observations,
    and trailing score statistics. No labels or time/seed/node IDs.
    Native missing data; never fill missing external measurements with zero.
    """
    assert d[["seed","nid","t"]].equals(d[["seed","nid","t"]].sort_values(["seed","nid","t"]))
    g=[d.seed,d.nid]
    delta=d.t.diff();boundary=d.seed.ne(d.seed.shift())|d.nid.ne(d.nid.shift())
    assert (boundary|delta.eq(1)).all()
    signals={h:np.asarray(scores[h],float) for h in V8.HEADS}
    signals["exposure"]=np.where(es>=0,es,np.nan)
    signals["report"]=np.asarray(report,float)
    x={}
    for h,v in signals.items():
        z=pd.Series(v,index=d.index)
        x["score_"+h]=z
        gg=z.groupby(g,sort=False)
        x["score_"+h+"_lag1"]=gg.shift(1)
        for w in (3,10):
            x["score_"+h+"_mean"+str(w)]=gg.transform(lambda a:a.rolling(w,min_periods=max(2,w//2)).mean())
            x["score_"+h+"_min"+str(w)]=gg.transform(lambda a:a.rolling(w,min_periods=max(2,w//2)).min())
    health=sorted(c for c in d if c.startswith(("health_","life_")))
    assert len(health)==46
    for c in health:x["obs_"+c]=d[c]
    for c in ("kie_received","kie_age","reported_proc_messages","reported_proc_busy_ms","reported_proc_queue_ms"):
        x["obs_"+c]=d[c]
    x["obs_exposure_valid"]=(es>=0).astype(float)
    x["obs_policy_observed"]=a.observed
    x["obs_policy_mismatch"]=a.mismatch
    x["obs_policy_authorized_disabled"]=a.authorized_disabled
    x["obs_policy_state"]=policy
    for role in V8.ROLES:x["role_"+role]=d.role.eq(role).astype(float)
    f=pd.DataFrame(x,index=d.index).astype(np.float32)
    assert not np.isinf(f.to_numpy()).any()
    assert not set(f)&set(META)
    f=augment(d,f)
    # Only current and historical observed values, no scheduled cause or edge truth.
    extra={}
    for name in ('obs_policy_observed','obs_policy_mismatch','obs_policy_authorized_disabled','obs_policy_state','obs_health_edge_coverage','obs_health_edge_down_fraction'):
        z=f[name]; gg=z.groupby([d.seed,d.nid],sort=False)
        for k in (3,10):
            extra[name+'_mean'+str(k)]=gg.transform(lambda a:a.rolling(k,min_periods=1).mean())
            extra[name+'_max'+str(k)]=gg.transform(lambda a:a.rolling(k,min_periods=1).max())
    return pd.concat([f,pd.DataFrame(extra,index=f.index)],axis=1).astype(np.float32)

def edge_hold(e,w):
    """Confirmed unreachable remains evidence for at most w windows.
    Positive bidirectional reachability immediately clears the state.
    Unknown remains unknown unless bounded prior evidence exists.
    No truth, endpoint ownership or schedule used."""
    if w==0:return e.confirmed.to_numpy(bool)
    # e is ordered by seed, undirected edge, time (V13.observe).
    ids=e[["seed","u","v"]]
    boundary=ids.ne(ids.shift()).any(axis=1)|e.t.diff().ne(1)
    reset=boundary|e.state.eq(V13.REACHABLE)
    g=reset.cumsum()
    last=e.t.where(e.confirmed).groupby(g,sort=False).ffill()
    return (e.confirmed|((e.t-last).between(0,w)&e.state.ne(V13.REACHABLE))).to_numpy(bool)

def edge_options(e):
    y=e.failed.eq(1).to_numpy()
    return {str(w):P.confusion(y,edge_hold(e,w)) for w in HORIZONS}

def prepare(root,s,c,model,evidence_dir,previous,calibration,out):
    d,cols,m,a,e=read(root,s,c)
    b,ev,r,hashes,original=V20.load_frozen(model,evidence_dir,previous)
    cp=calibration/"calibration.json";cal=json.loads(cp.read_text())
    assert hashes==cal["hashes"] and cols==b["features"]
    assert cal["cal"]==list(V20.CAL) and cal["test"]==list(V20.TEST)
    par=cal["parameters"]["joint"]
    t=time.perf_counter()
    scores=V12.scores(d,b);es=V9.score(d,ev,"pooled")
    report,policy=V20.evidence(d,a,r)
    q,z,ex=V20.decide(scores,par["cuts"],es,par["evidence_cut"],report|(policy==2))
    f=features(d,scores,es,report,a,policy)
    edges=V13.observe(e.assign(extra_missing=False));scheduled,physical=V13.episodes(edges,d)
    edge=V13.edge_metrics(edges)
    edge["retention_options"]=edge_options(edges)
    edge["scheduled_episodes"]=dict(total=len(scheduled),detected=sum(x["confirmed_detected"] for x in scheduled))
    edge["physical_episodes"]=dict(total=len(physical),detected=sum(x["detected"] for x in physical))
    meta=d[META].copy();meta["report_warning"]=report;meta["policy_warning"]=policy==2
    meta["policy_state"]=policy;meta["baseline_decision"]=z;meta["baseline_physical"]=ex
    for h in V8.HEADS:meta["baseline_"+h]=q[h]
    # Keep raw class/evidence scores in feature frame for later analysis.
    out.mkdir(parents=True,exist_ok=True)
    pd.concat([meta,f],axis=1).to_pickle(out/"fusion.pkl")
    # Separate observable edge stream and evaluation-only physical truth.
    edges[["seed","u","v","t","state","confirmed"]].to_pickle(out/"edge_observed.pkl")
    edges[["seed","u","v","t","failed"]].to_pickle(out/"edge_truth.pkl")
    res=dict(source=SOURCE,seed=s,condition=c,hours=24,profile=profile(s),lifetime=lifetime(s),
        split=split(s),hashes=hashes,calibration_hash=V9.sha(cp),
        background_digest=m["background_digest"],fault_episodes=m["fault_episodes"],
        world_hashes={k:V9.sha(root/k) for k in ("data.pkl","columns.json","transport.json","edges.csv","service_policy.csv")},
        fusion_hash=V9.sha(out/"fusion.pkl"),columns=list(f.columns),rows=len(d),edge=edge,
        edge_observed_hash=V9.sha(out/"edge_observed.pkl"),edge_truth_hash=V9.sha(out/"edge_truth.pkl"),
        wire=dict(kie_bytes=m["kie_wire_bytes"],probe_bytes=m["probe_wire_bytes"]),
        prepare_seconds=time.perf_counter()-t)
    (out/"manifest.json").write_text(json.dumps(res,indent=2))
    print("PREPARED",s,c,len(d),len(f.columns),flush=True)

def load(path,s,c):
    m=json.loads((path/"manifest.json").read_text())
    assert (m["seed"],m["condition"],m["split"])==(s,c,split(s))
    assert m["source"]==SOURCE and V9.sha(path/"fusion.pkl")==m["fusion_hash"]
    d=pd.read_pickle(path/"fusion.pkl")
    assert len(d)==m["rows"] and d.seed.eq(s).all()
    assert not set(m["columns"])&set(META)
    assert set(d.t.unique())==set(range(D.WARM,2880))
    return d,m

def load_split(root,seeds):
    ds=[];ms=[]
    for s,c in specs(seeds):
        d,m=load(root/f"v33-{split(s)}-{s}-{c}",s,c)
        if ms:
            for k in ("hashes","calibration_hash","columns"):assert m[k]==ms[0][k]
        ds.append(d);ms.append(m)
    return pd.concat(ds,ignore_index=True),ms

def reference_scores(d,m,root,calibration):
    tr=json.loads((root/"training.json").read_text())
    b,tr=REF.trained(root,{**m,"columns":tr["columns"]})
    cp=calibration/"calibration.json"
    c=json.loads(cp.read_text())
    assert c["training_hash"]==V9.sha(root/"training.json") and c["model_hash"]==tr["model_hash"]
    assert c["source_hashes"]==m["hashes"] and c["v20_calibration_hash"]==m["calibration_hash"]
    assert c["train"]==list(REF.TRAIN) and c["cal"]==list(REF.CAL) and c["test"]==list(REF.TEST)
    par=c["selected"]["balanced"]["params"]
    assert par=={"cut":0.9678545648246454,"keep_report":False}
    score=b["model"].predict_proba(d[b["columns"]].to_numpy(np.float32))[:,1]
    return score,par,{"model":tr["model_hash"],"calibration":V9.sha(cp)}


def labels(d):
    a=d.attack.ne("normal").to_numpy();f=d.fault.ne("none").to_numpy()
    return {"any":a|f,"attack":a,"fault":f}

def weights(seed,y):
    w=np.zeros(len(y),float)
    for k in np.unique(seed):
        for v in (False,True):
            ix=(seed==k)&(y==v)
            if ix.any():w[ix]=1/ix.sum()
    for v in (False,True):
        ix=y==v
        assert ix.any()
        w[ix]*=len(y)/(2*w[ix].sum())
    return w

def estimator(it):
    return HistGradientBoostingClassifier(max_iter=it,learning_rate=.06,max_leaf_nodes=31,
        min_samples_leaf=65,l2_regularization=10,early_stopping=False,random_state=117001)

def logit(s):
    s=np.clip(np.asarray(s,float),1e-6,1-1e-6)
    return np.log(s/(1-s))

def fusion_inputs(a,f):
    return np.column_stack([logit(a),logit(f)])





# Reuse frozen V32 experts. Stage 180 is the strong V31 hard flat.
STAGES=(90,180)
HEADS=("attack","fault")
ROUTER_TREES=15
FUSION_TREES=30
FRACTIONS=(.65,.85,.95,1.)
QUANTILES=(.85,.95,.99)
SPLITS=(.25,.5,.75)
VARIANTS=("flat","flat_hard")
def stage_model(old,flat,stage):
    return old["90"]["stage"] if stage==90 else flat["180"]["models"]["flat_hard"]

def branch_cost(stage):
    return V32.ALLOC[stage][1]+FUSION_TREES

def router_inputs(x,s):
    return np.column_stack([x,logit(s)]).astype(np.float32)

def branch_inputs(x,s,e):
    return np.column_stack([x,logit(s),logit(e)]).astype(np.float32)

def evidence(d):
    return d.report_warning.to_numpy(bool)|d.obs_health_edge_down_fraction.gt(0).to_numpy()

def old_models(root,m):
    return V32.load_models(root/"v32",m,root)

def fit(root,out,capacity,flatref):
    d,ms=V32.load_split(root,DEV);cols=ms[0]["columns"]
    old,flat,hashes=old_models(flatref,ms[0])
    x=d[cols].to_numpy(np.float32);ys=labels(d);seed=d.seed.to_numpy()
    stage=capacity;s=stage_model(old,flat,stage).predict_proba(x)[:,1]
    normal=~ys["any"];cut=float(np.quantile(s[normal],.9995))
    q=router_inputs(x,s);routers={};fusion={}
    for h in HEADS:
        # Learn which missed class warrants spending expert work.
        y=ys[h]&(s<=cut)
        routers[h]=estimator(ROUTER_TREES).fit(q,y,sample_weight=weights(seed,y))
        e=old[str(stage)]["specialist"][h].predict_proba(x)[:,1]
        f=branch_inputs(x,s,e)
        fusion[h]=estimator(FUSION_TREES).fit(f,ys[h],sample_weight=V32.focus(seed,ys[h],s))
        del f
    # Extra flat control using exactly the same new labeled DEV worlds.
    # It also receives the frozen primary score, but no selective routing.
    # Budget accounts for the primary trees.
    cap=180 if stage==90 else 450
    fresh=estimator(cap-stage).fit(q,ys["any"],sample_weight=V32.focus(seed,ys["any"],s))
    out.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(routers=routers,fusion=fusion,fresh=fresh,columns=cols),out/"model.joblib",compress=3)
    tr=dict(train=list(FIT_SEEDS),dev=list(DEV),cal=list(CAL),test=list(TEST),columns=cols,capacity=stage,
        hashes=ms[0]["hashes"],v20_calibration_hash=ms[0]["calibration_hash"],model_hash=V9.sha(out/"model.joblib"),
        old_hashes=hashes,worlds=[dict(seed=m["seed"],hash=m["fusion_hash"]) for m in ms],rows=len(d),router_target_cut=cut)
    (out/"training.json").write_text(json.dumps(tr,indent=2))

def load_models(root,m,flatref):
    old,flat,oh=old_models(flatref,m)
    b={};hh={"old":oh}
    for stage in STAGES:
        k=str(stage);p=root/f"v33-model-{stage}";tr=json.loads((p/"training.json").read_text())
        assert tr["train"]==list(FIT_SEEDS) and tr["dev"]==list(DEV) and tr["cal"]==list(CAL) and tr["test"]==list(TEST)
        assert tr["capacity"]==stage and tr["old_hashes"]==oh and tr["columns"]==m["columns"]
        assert tr["hashes"]==m["hashes"] and tr["v20_calibration_hash"]==m["calibration_hash"]
        assert tr["model_hash"]==V9.sha(p/"model.joblib")
        b[k]=joblib.load(p/"model.joblib");hh[k]=tr["model_hash"]
    return b,old,flat,hh

def full_scores(d,x,m,old,flat,stage):
    s=stage_model(old,flat,stage).predict_proba(x)[:,1];q=router_inputs(x,s)
    r={h:m["routers"][h].predict_proba(q)[:,1] for h in HEADS}
    z={h:m["fusion"][h].predict_proba(branch_inputs(x,s,old[str(stage)]["specialist"][h].predict_proba(x)[:,1]))[:,1] for h in HEADS}
    return s,r,z,m["fresh"].predict_proba(q)[:,1]

def routes(s,r,policy,ev,par):
    a=(s>par["base_cut"])|policy
    # No expert can veto a primary alarm. Branches may be activated
    # independently, only on non-alerting rows.
    g={h:(r[h]>par["route"][h])&~a for h in HEADS}
    if par["evidence"]:g["fault"]|=ev&~a
    return a,g

def offline(s,r,z,policy,ev,par):
    a,g=routes(s,r,policy,ev,par)
    for h in HEADS:a|=g[h]&(z[h]>par["cut"][h])
    return a,np.column_stack([g[h] for h in HEADS])

def cascade_alarm(d,x,m,old,flat,par):
    stage=par["stage"];s=stage_model(old,flat,stage).predict_proba(x)[:,1]
    policy=d.policy_warning.to_numpy(bool);a=(s>par["base_cut"])|policy
    ix=~a;q=router_inputs(x[ix],s[ix]);r={}
    for h in HEADS:
        r[h]=np.zeros(len(s))
        if ix.any():r[h][ix]=m["routers"][h].predict_proba(q)[:,1]
    a,g=routes(s,r,policy,evidence(d),par)
    for h in HEADS:
        j=g[h]
        if j.any():
            e=old[str(stage)]["specialist"][h].predict_proba(x[j])[:,1]
            z=m["fusion"][h].predict_proba(branch_inputs(x[j],s[j],e))[:,1]
            a[j]|=z>par["cut"][h]
    return a,np.column_stack([g[h] for h in HEADS])

def tree_total(stage,n,nonbase,g):
    return stage*n+2*ROUTER_TREES*nonbase+branch_cost(stage)*int(g.sum())

def branch_cut(z,normal,gate,remaining):
    v=z[normal&gate]
    return float(V9.allowed_cut(v,remaining)) if len(v) else 1.

def fit_cuts(s,r,z,normal,policy,ev,stage,k,fraction,quantile,split,force):
    bc=V31.cut_for(s,normal,policy,max(int(k*fraction),int((normal&policy).sum())))
    base=(s>bc)|policy
    pool=normal&~base
    if not pool.any():return None
    par=dict(stage=stage,base_cut=bc,route={h:float(np.quantile(r[h][pool],quantile)) for h in HEADS},evidence=force,cut={})
    a,g=routes(s,r,policy,ev,par)
    remaining=k-int((normal&a).sum())
    if remaining<0:return None
    par["cut"]["attack"]=branch_cut(z["attack"],normal&~a,g["attack"],int(remaining*split))
    a|=g["attack"]&(z["attack"]>par["cut"]["attack"])
    par["cut"]["fault"]=branch_cut(z["fault"],normal&~a,g["fault"],k-int((normal&a).sum()))
    # Fault overlap with attack cannot increase the allocated union budget.
    a,g=offline(s,r,z,policy,ev,par)
    assert int((a&normal).sum())<=k
    cost=tree_total(stage,len(s),int((~base).sum()),g)/len(s)
    return par,a,g,cost

def calibrate(root,hierarchy,model,reference,refcal,prevcal,v28cal,flatref,out):
    d,ms=load_split(root,CAL);b,old,flat,mhash=load_models(hierarchy,ms[0],flatref)
    ref,prior,typed,hashes=V30.frozen(d,ms[0],model,reference,refcal,prevcal,v28cal)
    ys=labels(d);normal=~ys["any"];policy=d.policy_warning.to_numpy(bool);ev=evidence(d)
    x=d[ms[0]["columns"]].to_numpy(np.float32)
    budgets={"matched":int((normal&ref).sum()),"strict":int(.0003*normal.sum())}
    cond={c:np.isin(d.seed.to_numpy(),[s for s in CAL if condition_for(s)==c]) for c in CONDITIONS}
    support=V28.supported(d)
    fscore={k+"_"+h:m["models"][h].predict_proba(x)[:,1] for k,m in flat.items() for h in VARIANTS}
    cs={str(stage):full_scores(d,x,b[str(stage)],old,flat,stage) for stage in STAGES}
    fscore["180_dev"]=cs["90"][3];fscore["450_dev"]=cs["180"][3]
    selections={};details=[]
    for budget,k in budgets.items():
        selections[budget]={}
        for capacity in CAPACITIES:
            controls=[]
            for h in ("flat","flat_hard","dev"):
                name=str(capacity)+"_"+h;s=fscore[name]
                for mode in V31.MODES:
                    par=V31.thresholds(d,s,normal,policy,k,mode);al=V31.alarm(d,s,par)
                    z=V32.counts(d,al,ys,cond);z.update(name=name,mode=mode,params=par,mean_trees=capacity)
                    controls.append(z)
            base=max(controls,key=V32.rank);basealarm=V31.alarm(d,fscore[base["name"]],base["params"])
            base["unsupported"]=int((V21.notify(d,V21.confirm(d,basealarm))&~support).sum())
            candidates=[]
            for stage in STAGES:
                if stage+2*ROUTER_TREES>capacity:continue
                s,r,z,_=cs[str(stage)]
                for fraction in FRACTIONS:
                    for q in QUANTILES:
                        for split in SPLITS:
                            for force in (False,True):
                                got=fit_cuts(s,r,z,normal,policy,ev,stage,k,fraction,q,split,force)
                                if got is None:continue
                                par,al,g,cost=got
                                if cost>capacity:continue
                                v=V32.counts(d,al,ys,cond)
                                v.update(name="cascade",params=par,mean_trees=cost,route_rate=float(g.any(axis=1).mean()),attack_route=float(g[:,0].mean()),fault_route=float(g[:,1].mean()))
                                candidates.append(v)
            assert candidates
            trial=max(candidates,key=V32.rank);eligible=[]
            for z in [trial]+[q for q in candidates if V32.dominates(q,base)]:
                par=z["params"];s,r,u,_=cs[str(par["stage"])]
                al,_=offline(s,r,u,policy,ev,par)
                z["unsupported"]=int((V21.notify(d,V21.confirm(d,al))&~support).sum())
                if V32.dominates(z,base) and z["unsupported"]<=base["unsupported"]:eligible.append(z)
            selected=max(eligible,key=V32.rank) if eligible else None
            selections[budget][str(capacity)]=dict(flat=base,trial=trial,selected=selected,eligible=len(eligible),candidates=len(candidates))
            details.extend(dict(budget=budget,capacity=capacity,**z) for z in candidates)
    out.mkdir(parents=True,exist_ok=True)
    res=dict(train=list(FIT_SEEDS),dev=list(DEV),cal=list(CAL),test=list(TEST),model_hashes=mhash,frozen_hashes=hashes,budgets=budgets,selected=selections,worlds=ms)
    (out/"calibration.json").write_text(json.dumps(res,indent=2))
    (out/"candidates.json").write_text(json.dumps(details))
    print("V33_CAL",json.dumps(dict(budgets=budgets,selected=selections)),flush=True)

def evaluate(path,s,c,hierarchy,model,cal,reference,refcal,prevcal,v28cal,flatref,out):
    d,m=load(path,s,c);b,old,flat,mhash=load_models(hierarchy,m,flatref)
    cp=cal/"calibration.json";r=json.loads(cp.read_text())
    assert r["model_hashes"]==mhash and r["test"]==list(TEST) and r["cal"]==list(CAL) and r["dev"]==list(DEV)
    ref,prior,typed,hashes=V30.frozen(d,m,model,reference,refcal,prevcal,v28cal);assert hashes==r["frozen_hashes"]
    ys=labels(d);normal=~ys["any"];support=V28.supported(d);policy=d.policy_warning.to_numpy(bool);ev=evidence(d)
    x=d[m["columns"]].to_numpy(np.float32)
    e,truth=V28.read_edges(path,m);edge=V28.edge_hold(e,3)
    assert P.confusion(truth.failed.eq(1).to_numpy(),edge)==m["edge"]["retention_options"]["3"]
    arms={"v23a":ref,"v28":prior};costs={}
    for budget,bycap in r["selected"].items():
        for k,z in bycap.items():
            for h in ("flat","trial","selected"):
                arm=budget+"_"+k+"_cal_"+h
                spec=z[h] if z[h] is not None else z["flat"]
                if spec["name"]=="cascade":
                    par=spec["params"];stage=par["stage"];mm=b[str(stage)]
                    (al,g),elapsed=V32.timed(lambda:cascade_alarm(d,x,mm,old,flat,par))
                    ss,rr,uu,_=full_scores(d,x,mm,old,flat,stage);aa,gg=offline(ss,rr,uu,policy,ev,par)
                    np.testing.assert_array_equal(al,aa);np.testing.assert_array_equal(g,gg)
                    nonbase=int((~((ss>par["base_cut"])|policy)).sum());trees=tree_total(stage,len(d),nonbase,g)
                else:
                    cap,h0=spec["name"].split("_",1)
                    if h0=="dev":
                        stage=90 if cap=="180" else 180
                        def fn():
                            ss=stage_model(old,flat,stage).predict_proba(x)[:,1]
                            score=b[str(stage)]["fresh"].predict_proba(router_inputs(x,ss))[:,1]
                            return V31.alarm(d,score,spec["params"]),np.zeros((len(d),2),bool)
                    else:
                        fm=flat[cap]["models"][h0]
                        def fn():return V31.alarm(d,fm.predict_proba(x)[:,1],spec["params"]),np.zeros((len(d),2),bool)
                    (al,g),elapsed=V32.timed(fn);trees=int(cap)*len(d)
                arms[arm]=al;costs[arm]=dict(trees=trees,routed=int(g.any(axis=1).sum()),attack_routed=int(g[:,0].sum()),fault_routed=int(g[:,1].sum()),seconds=elapsed,rows=len(d))
    # Frozen V32 trial controls, no new threshold tuning.
    prevcp=flatref/"v32-calibration"/"calibration.json";prev=json.loads(prevcp.read_text())
    assert prev["cal"]==list(V32.CAL) and prev["test"]==list(V32.TEST)
    assert prev["model_hashes"]==mhash["old"]
    for budget,bycap in prev["selected"].items():
        for k,z in bycap.items():
            arm=budget+"_"+k+"_v32";par=z["trial"]["params"];stage=par["stage"]
            (al,g),elapsed=V32.timed(lambda:V32.cascade_alarm(x,old[str(stage)],policy,par))
            arms[arm]=al;costs[arm]=dict(trees=stage*len(d)+(450-stage)*int(g.sum()),routed=int(g.sum()),attack_routed=int(g.sum()),fault_routed=int(g.sum()),seconds=elapsed,rows=len(d))
    res=dict(seed=s,condition=c,model=mhash,calibration=V9.sha(cp),frozen=hashes,selection=r["selected"],arms={},costs=costs,
        normal=int(normal.sum()),fault=int(ys["fault"].sum()),attack=int(ys["attack"].sum()),anomaly=int(ys["any"].sum()))
    # Precompute common correctly associated non-node evidence once.
    # Label mapping is evaluation only, never fed to an alarm.
    er=V28.correlate_for_evaluation(d,e,edge,np.zeros(len(d),bool),typed)
    fi=np.flatnonzero(ys["fault"]);f=d.iloc[fi];eid=pd.factorize(pd.MultiIndex.from_frame(f[["seed","nid","fault_episode","fault"]]))[0]
    groups={tuple(k):g.index.to_numpy() for k,g in f.groupby(["seed","nid","fault_episode","fault"],sort=False)}
    extra=np.zeros(len(d),bool)
    # Reconstruct matched edge and typed evidence exactly as V28.
    ed=e[["seed","u","v","t"]].copy();ed["alarm"]=edge;idx=ed.set_index(["seed","u","v","t"]).alarm
    topo=Topology(s)
    for (seed,nid,ep,h),g in f.groupby(["seed","nid","fault_episode","fault"],sort=False):
        ix=g.index.to_numpy()
        if h=="link_failure":
            u,v=sorted((int(nid),min(topo.adj[int(nid)])))
            hit=idx.reindex(pd.MultiIndex.from_arrays([np.full(len(g),seed),np.full(len(g),u),np.full(len(g),v),g.t.to_numpy()],names=idx.index.names))
            assert hit.notna().all();extra[ix]=hit.to_numpy(bool)
        elif h in typed:extra[ix]=typed[h][ix]
    assert int(extra.sum())==sum(z["union_hits"] for z in er)
    common=np.logical_or.reduce(list(typed.values()))
    for name,al in arms.items():
        em=al|common;cov=(al|extra)[fi]
        sent=V21.notify(d,V21.confirm(d,al));emitted=V21.notify(d,V21.confirm(d,em))
        res["arms"][name]=dict(tp=int((al&ys["any"]).sum()),fp=int((al&normal).sum()),
            fault_tp=int((al&ys["fault"]).sum()),attack_tp=int((al&ys["attack"]).sum()),
            emitted_fp=int((em&normal).sum()),coverage=int(cov.sum()),
            episodes=int(np.count_nonzero(np.bincount(eid,weights=cov))),episode_total=len(er),
            unsupported=int((sent&~support).sum()),emitted_unsupported=int((emitted&~support).sum()),
            by_fault={h:dict(tp=int((al&d.fault.eq(h).to_numpy()).sum()),total=int(d.fault.eq(h).sum())) for h in sorted(set(d.fault)-{"none"})})
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("V33_WORLD",s,c,json.dumps({h:{k:v[k] for k in ("fault_tp","fp","coverage")} for h,v in res["arms"].items() if "_cal_" in h}),flush=True)
def aggregate(root,out):
    table=[];delta=[];faults=[];costtable=[]
    metric={"recall":"tp","fpr":"fp","technical_recall":"fault_tp","attack_recall":"attack_tp",
        "all_node_fpr":"emitted_fp","matched_coverage":"coverage","episode_recall":"episodes"}
    denom={"recall":"anomaly","fpr":"normal","technical_recall":"fault","attack_recall":"attack",
        "all_node_fpr":"normal","matched_coverage":"fault","episode_recall":"episode_total"}
    for c in CONDITIONS:
        rr=[json.loads((root/f"v33-result-{s}-{c}"/"summary.json").read_text()) for s in TEST]
        assert [x["seed"] for x in rr]==list(TEST) and all(x["condition"]==c for x in rr)
        for k in ("model","calibration","frozen"):assert all(x[k]==rr[0][k] for x in rr)
        assert all(x["selection"]==rr[0]["selection"] for x in rr)
        names=list(rr[0]["arms"])
        rng=np.random.default_rng(121301)
        ix=np.concatenate([rng.choice([i for i,s in enumerate(TEST) if index(s)%6==j],size=(10000,2),replace=True) for j in range(6)],axis=1)
        arrays={}
        for name in names:
            z=dict(condition=c,arm=name);arrays[name]={}
            for h,k in metric.items():
                a=np.array([x["arms"][name][k] for x in rr]);n=np.array([x["arms"][name]["episode_total"] if h=="episode_recall" else x[denom[h]] for x in rr])
                z[k]=int(a.sum());z[h]=float(a.sum()/n.sum());arrays[name][h]=(a,n)
            for k in ("unsupported","emitted_unsupported"):z[k]=sum(x["arms"][name][k] for x in rr)
            if name in rr[0]["costs"]:
                cs=[x["costs"][name] for x in rr];n=sum(v["rows"] for v in cs)
                z.update(mean_trees=sum(v["trees"] for v in cs)/n,route_rate=sum(v["routed"] for v in cs)/n,attack_route=sum(v["attack_routed"] for v in cs)/n,fault_route=sum(v["fault_routed"] for v in cs)/n,
                    inference_us=1e6*sum(v["seconds"] for v in cs)/n)
                costtable.append(dict(condition=c,arm=name,**{k:z[k] for k in ("mean_trees","route_rate","attack_route","fault_route","inference_us")}))
            table.append(z)
            for h in sorted(set().union(*(x["arms"][name]["by_fault"] for x in rr))):
                vals=[x["arms"][name]["by_fault"].get(h,dict(tp=0,total=0)) for x in rr]
                tp=sum(v["tp"] for v in vals);n=sum(v["total"] for v in vals)
                faults.append(dict(condition=c,arm=name,kind=h,tp=tp,total=n,recall=tp/n))
        pairs=[]
        for budget in BUDGETS:
            for capacity in CAPACITIES:
                k=budget+"_"+str(capacity)+"_cal_"
                pairs.extend([("trial_vs_flat",k+"trial",k+"flat"),("selected_vs_flat",k+"selected",k+"flat")])
                pairs.extend([("vs_v23a",k+"trial","v23a"),("vs_v28",k+"trial","v28"),("vs_v32",k+"trial",budget+"_"+str(capacity)+"_v32")])
        for hyp,a,b in pairs:
            for h in metric:
                x,n=arrays[a][h];y,ny=arrays[b][h];np.testing.assert_array_equal(n,ny)
                boot=(x[ix].sum(axis=1)-y[ix].sum(axis=1))/n[ix].sum(axis=1)
                delta.append(dict(condition=c,hypothesis=hyp,arm=a,reference=b,metric=h,delta_pp=float(100*(x.sum()-y.sum())/n.sum()),ci95=(100*np.quantile(boot,[.025,.975])).tolist()))
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("architecture",table),("paired_deltas",delta),("by_fault",faults),("costs",costtable)):pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    (out/"summary.json").write_text(json.dumps(dict(table=table,paired_deltas=delta,by_fault=faults),indent=2))
    sel=rr[0]["selection"]
    (out/"selection.json").write_text(json.dumps(sel,indent=2))
    print("V33_RESULTS",json.dumps([z for z in table if "_cal_" in z["arm"] or z["arm"].endswith("_v32") or z["arm"] in ("v23a","v28")]),flush=True)
    print("V33_DELTAS",json.dumps([z for z in delta if z["hypothesis"]!="diagnostic" and z["metric"] in ("recall","technical_recall","attack_recall","fpr","matched_coverage","all_node_fpr")]),flush=True)
    print("V33_SELECTION",json.dumps(sel),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("world","prepare","fit","calibrate","evaluate","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=CONDITIONS)
    p.add_argument("--capacity",type=int,choices=STAGES)
    for k in ("input","model","evidence","previous","calibration","reference","reference-calibration","previous-calibration","hierarchy","v28-calibration","flatref","out"):p.add_argument("--"+k,type=Path)
    a=p.parse_args()
    if a.mode=="world":world(a.seed,a.condition,a.out)
    elif a.mode=="prepare":prepare(a.input,a.seed,a.condition,a.model,a.evidence,a.previous,a.calibration,a.out)
    elif a.mode=="fit":fit(a.input,a.out,a.capacity,a.flatref)
    elif a.mode=="calibrate":calibrate(a.input,a.hierarchy,a.model,a.reference,a.reference_calibration,a.previous_calibration,a.v28_calibration,a.flatref,a.out)
    elif a.mode=="evaluate":evaluate(a.input,a.seed,a.condition,a.hierarchy,a.model,a.calibration,a.reference,a.reference_calibration,a.previous_calibration,a.v28_calibration,a.flatref,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
