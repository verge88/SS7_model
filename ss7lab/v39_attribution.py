"""V39: preserve generic detection, learn independent cause attribution and rescue.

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
from . import v33_routing as V33
from . import v34_correction as V34
from . import v35_protected as V35
from . import v36_robust as V36
from . import v37_tail as V37
from . import v38_independent as V38
from .network import Topology

TRAIN=()
CAL=tuple(range(127101,127125))
TEST=tuple(range(127201,127213))
CERT=tuple(range(127301,127325))
CONDITIONS=V22.CONDITIONS
ARMS=("flat","parallel","hierarchical")
STRUCTURES=("separate","joint")
CAPACITIES=(180,450)
DEV=V38.CAL
assert not set(CAL+TEST+CERT)&set(V38.CAL+V38.TEST+V38.CERT)
assert not set(CAL+TEST+CERT)&set(V37.CAL+V37.TEST+V37.CERT)
assert not set(CAL+TEST+CERT)&set(V36.CAL+V36.TEST)
assert not set(CAL+TEST)&set(V35.CAL+V35.TEST)
assert not set(CAL+TEST)&set(V34.CAL+V34.TEST)
assert not set(CAL+TEST)&set(V33.CAL+V33.TEST)
assert not set(CAL+TEST)&set(V32.CAL+V32.TEST)
assert not set(CAL+TEST)&set(V31.CAL+V31.TEST)
assert not set(CAL+TEST)&set(V30.CAL+V30.TEST)
UPPERS=("linear","nonlinear")
SKIPS=("scores","skip")
assert not set(CAL+TEST)&set(V29.CAL+V29.TEST)
INPUTS=("all","observed")
BUDGETS=("matched","strict","robust")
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
assert len(set(TRAIN+CAL+TEST+CERT))==60

def split(s):
    if s in TRAIN:return "train"
    if s in CAL:return "cal"
    if s in TEST:return "test"
    if s in CERT:return "cert"
    raise ValueError(s)
def index(s):return {"train":TRAIN,"cal":CAL,"test":TEST,"cert":CERT}[split(s)].index(s)
def duration(s):return 24
def profile(s):return V8.PROFILES[index(s)%3]
def lifetime(s):return "standard" if index(s)%6<3 else "long_tail"
def condition_for(s):return CONDITIONS[index(s)//(12 if s in CAL or s in CERT else 6)]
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
        d,m=load(root/f"v39-{split(s)}-{s}-{c}",s,c)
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









# Original detectors remain frozen; new attribution models fit on DEV only.
ATTACKS=tuple(V3.ATTACKS)
FAULTS=("fault","service_config_fault","report_freeze","link_failure")
TARGET=.0003
MODES=("matched","strict","robust")
CAPS={"matched":None,"strict":TARGET,"robust":.00023}
FRACTIONS=(.15,.30,.45,.60,.75,.90,1.)
ORDERS=(ATTACKS,tuple(reversed(ATTACKS)))
FAULT_ORDERS=(FAULTS,("service_config_fault","report_freeze","link_failure","fault"),("fault",),FAULTS[1:])

def cut(s,k):
    s=np.asarray(s,float)
    assert np.isfinite(s).all() and k>=0
    if not len(s) or k>=len(s):return 0.
    return max(0.,float(np.partition(s,len(s)-k-1)[len(s)-k-1]))

def any_head(heads,n):
    return np.logical_or.reduce(list(heads.values())) if heads else np.zeros(n,bool)

def allocate(scores,order,base,groups,extra_limits=None):
    """Allocate remaining FP in each stratum, counting the exact union.
    The emitted score thresholds are global and never depend on labels.
    """
    used=base.copy();cuts={}
    if any(int(used[ix].sum())>k for _,ix,k in groups):return None
    for i,h in enumerate(order):
        rem=len(order)-i
        bounds=[cut(scores[h][ix][~used[ix]],(k-int(used[ix].sum()))//rem) for _,ix,k in groups]
        if extra_limits and h in extra_limits:
            bounds.extend(cut(scores[h][ix],k) for ix,k in extra_limits[h])
        t=max(bounds,default=0.)
        cuts[h]=t;used|=scores[h]>t
    assert all(int(used[ix].sum())<=k for _,ix,k in groups)
    return cuts

def groups_for(d,normal,budget,k):
    g=[("pooled",np.flatnonzero(normal),k)]
    if budget=="robust":
        for c in CONDITIONS:
            ix=np.flatnonzero(normal&np.isin(d.seed,[s for s in CAL if condition_for(s)==c]))
            g.append((c,ix,int(.00025*len(ix))))
        for s in CAL:
            ix=np.flatnonzero(normal&d.seed.eq(s).to_numpy())
            g.append((str(s),ix,int(.00045*len(ix))))
    return g

def get_heads(d):
    return {h:d["baseline_"+h].to_numpy(bool) for h in ATTACKS}

def decisions(d,ascore,fscore,par):
    a=get_heads(d) if par["attack"]=="frozen" else {h:ascore[h]>t for h,t in par["acuts"].items()}
    f={h:fscore[h]>t for h,t in par["fcuts"].items()}
    fa=any_head(f,len(d))|d.policy_warning.to_numpy(bool)
    aa=any_head(a,len(d))
    return aa|fa,a,f,fa

def sources(d,m,model,reference,refcal,prevcal,v28cal,flatref):
    ref,prior,typed,hashes=V30.frozen(d,m,model,reference,refcal,prevcal,v28cal)
    b,tr=V28.trained(model,m);fs=V28.predict(d,b)
    # Finite original scores from the prepared V20 stack.
    # Negative unavailable scores cannot exceed a nonnegative cut.
    a={h:np.nan_to_num(d["score_"+h].to_numpy(float),nan=-1.,posinf=-1.,neginf=-1.) for h in ATTACKS}
    f={h:np.nan_to_num(fs[h],nan=-1.,posinf=-1.,neginf=-1.) for h in FAULTS}
    p36,p35,p34,p33,old,flat,mhash=V36.load_models(flatref/"v36",m,flatref)
    cp=flatref/"v36-calibration"/"calibration.json";r=json.loads(cp.read_text())
    assert r["model_hashes"]==mhash and r["cal"]==list(V36.CAL) and r["test"]==list(V36.TEST)
    x=d[m["columns"]].to_numpy(np.float32)
    baseline={"v23a":ref,"v28":prior}
    for mode in MODES:
        par=r["selected"][mode]["180"]["trial"]["params"];stage=str(par["stage"])
        al,_=V36.cascade_alarm(d,x,p36[stage],p35[stage],p34[stage],old,flat,par)
        baseline["v36_"+mode]=al
    hashes={**hashes,"v36":mhash,"v36_calibration":V9.sha(cp)}
    return a,f,baseline,typed,hashes

def summary_counts(d,al,heads,fault,ys,cond):
    normal=~ys["any"];attack=ys["attack"];faultonly=ys["fault"]&~attack
    aa=any_head(heads,len(d))
    truth={h:d.attack.eq(h).to_numpy() for h in ATTACKS}
    z={"tp":int((al&ys["any"]).sum()),"fp":int((al&normal).sum()),
       "attack_tp":int((al&attack).sum()),"fault_tp":int((al&ys["fault"]).sum()),
       "typed_attack_tp":int((aa&attack).sum()),"typed_fault_tp":int((fault&ys["fault"]).sum()),
       "fault_only_as_attack":int((aa&faultonly).sum()),
       "attack_channel_fp":int((aa&~attack).sum()),"fault_channel_fp":int((fault&~ys["fault"]).sum()),
       "attack_only_as_fault":int((fault&attack&~ys["fault"]).sum()),
       "class_tp":{h:int((heads.get(h,np.zeros(len(d),bool))&truth[h]).sum()) for h in ATTACKS},
       "conditions":{}}
    for c,mask in cond.items():
        z["conditions"][c]={"fp":int((al&normal&mask).sum()),"attack_tp":int((al&attack&mask).sum()),
           "fault_tp":int((al&ys["fault"]&mask).sum()),"typed_attack_tp":int((aa&attack&mask).sum()),
           "class_tp":{h:int((heads.get(h,np.zeros(len(d),bool))&truth[h]&mask).sum()) for h in ATTACKS}}
    return z

def deficits(z,base,raw):
    # No loss of any original class-specific true positives within
    # either scenario condition. Generic coverage vs V36 measured
    # separately, so a technical alarm cannot masquerade as attack type.
    losses=[]
    for c in CONDITIONS:
        x=z["conditions"][c];b=base["conditions"][c];a=raw["conditions"][c]
        losses.extend([max(0,b["attack_tp"]-x["attack_tp"]),max(0,b["fault_tp"]-x["fault_tp"]),max(0,a["typed_attack_tp"]-x["typed_attack_tp"])])
        losses.extend(max(0,a["class_tp"][h]-x["class_tp"][h]) for h in ATTACKS)
    return sum(losses)


# Separate six-class attack model (normal/nonattack + five classes)
# and binary fault model. Mixed attack/fault windows can activate both.
CLASS_NAMES=("normal",)+ATTACKS
ATTACK_ITER=60
FAULT_ITER=90
RESCUE_SHARES=(0.,.25,.5,.75,1.)
CAUSE_RATES=(.0005,.001,.002)
FAULT_RATES=(.001,.005)
BASES=("v23a","v36_matched","v36_strict","v36_robust")
FAMILIES=("gate","preserve","rescue","preserve_rescue")

def class_weights(seed,y):
    w=np.zeros(len(y),float)
    for k in np.unique(seed):
        for h in np.unique(y):
            ix=(seed==k)&(y==h)
            if ix.any():w[ix]=1/ix.sum()
    return w*len(w)/w.sum()

def fit(root,out):
    d,ms=V38.load_split(root,DEV);cols=ms[0]["columns"]
    x=d[cols].to_numpy(np.float32);seed=d.seed.to_numpy()
    a=d.attack.to_numpy();f=d.fault.ne("none").to_numpy()
    assert set(a)==set(CLASS_NAMES)
    # No condition, label, node ID or seed in the feature matrix.
    # Seed is used solely for world/class balancing.
    ma=estimator(ATTACK_ITER).fit(x,a,sample_weight=class_weights(seed,a))
    mf=estimator(FAULT_ITER).fit(x,f,sample_weight=class_weights(seed,f))
    out.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(attack=ma,fault=mf,columns=cols),out/"model.joblib",compress=3)
    tr=dict(dev=list(DEV),cal=list(CAL),cert=list(CERT),test=list(TEST),columns=cols,
        source_hashes=ms[0]["hashes"],v20_calibration_hash=ms[0]["calibration_hash"],
        model_hash=V9.sha(out/"model.joblib"),rows=len(d),
        worlds=[dict(seed=m["seed"],hash=m["fusion_hash"]) for m in ms])
    (out/"training.json").write_text(json.dumps(tr,indent=2))
    print("V39_FIT",len(d),flush=True)

def trained(root,m):
    t=json.loads((root/"training.json").read_text())
    assert t["dev"]==list(DEV) and t["cal"]==list(CAL) and t["cert"]==list(CERT) and t["test"]==list(TEST)
    assert t["columns"]==m["columns"] and t["source_hashes"]==m["hashes"] and t["v20_calibration_hash"]==m["calibration_hash"]
    assert t["model_hash"]==V9.sha(root/"model.joblib")
    b=joblib.load(root/"model.joblib")
    assert b["columns"]==m["columns"]
    return b,dict(model=t["model_hash"],training=V9.sha(root/"training.json"))

def learned(d,m,root):
    b,h=trained(root,m);x=d[b["columns"]].to_numpy(np.float32)
    a=b["attack"].predict_proba(x);f=b["fault"].predict_proba(x)[:,1]
    cols=list(b["attack"].classes_)
    per={k:a[:,cols.index(k)] for k in ATTACKS}
    best=np.argmax(np.column_stack(list(per.values())),axis=1)
    return dict(attack=1-a[:,cols.index("normal")],fault=f,per=per,best=best),h

def union_alarm(base,raw,policy,learn,par):
    al=base|policy
    if par["preserve"]:al|=raw
    al|=(learn["attack"]>par["attack_rescue"])|(learn["fault"]>par["fault_rescue"])
    return al

def rescue_cuts(base,learn,groups,share):
    if any(int(base[ix].sum())>k for _,ix,k in groups):return None
    # Allocate an exact union budget, not independent channel budgets.
    ac=max(cut(learn["attack"][ix][~base[ix]],int((k-base[ix].sum())*share)) for _,ix,k in groups)
    after=base|(learn["attack"]>ac)
    fc=max(cut(learn["fault"][ix][~after[ix]],k-int(after[ix].sum())) for _,ix,k in groups)
    al=after|(learn["fault"]>fc)
    assert all(int(al[ix].sum())<=k for _,ix,k in groups)
    return float(ac),float(fc)

def cause_cuts(d,al,ah,learn,cond,rate,frate):
    # Attribution only within a node alarm: adding a type cannot create
    # another alarmed normal node-window. Preserve original gated heads.
    raw=any_head(ah,len(d));ac={}
    for i,h in enumerate(ATTACKS):
        # No learned type assigned if any original attack head fires.
        eligible=al&~raw&(learn["best"]==i)
        bounds=[]
        for mask in cond.values():
            neg=mask&d.attack.ne(h).to_numpy()
            bounds.append(cut(learn["per"][h][neg&eligible],int(rate*neg.sum())))
            faultonly=mask&d.attack.eq("normal").to_numpy()&d.fault.ne("none").to_numpy()
            bounds.append(cut(learn["per"][h][faultonly&eligible],int(rate*faultonly.sum()/len(ATTACKS))))
        ac[h]=max(bounds)
    bounds=[]
    for mask in cond.values():
        neg=mask&d.fault.eq("none").to_numpy()
        bounds.append(cut(learn["fault"][neg&al],int(rate*neg.sum())))
        ao=neg&d.attack.ne("normal").to_numpy()
        bounds.append(cut(learn["fault"][ao&al],int(frate*ao.sum())))
    return ac,max(bounds)

def classify(d,al,ah,learn,typed,par):
    raw=any_head(ah,len(d))
    heads={h:al&(ah[h]|(~raw&(learn["best"]==i)&(learn["per"][h]>par["class_cuts"][h]))) for i,h in enumerate(ATTACKS)}
    fa=al&(learn["fault"]>par["fault_cut"])
    tc={h:v&fa for h,v in typed.items()}
    # Invariant: labels never create extra node-window alarms.
    assert not (any_head(heads,len(d))&~al).any() and not (fa&~al).any()
    return heads,fa,tc

def fit_rank(z):
    return (-z["deficit"],z["tp"],z["typed_attack_tp"],sum(z["class_tp"].values()),z["typed_fault_tp"],-z["fp"])

def calibrate(root,model,reference,refcal,prevcal,v28cal,flatref,attribution,out):
    d,ms=load_split(root,CAL)
    _,_,base,typed,hashes=V38.sources(d,ms[0],model,reference,refcal,prevcal,v28cal,flatref)
    learn,lh=learned(d,ms[0],attribution);hashes={**hashes,"attribution":lh}
    ys=labels(d);normal=~ys["any"];policy=d.policy_warning.to_numpy(bool)
    cond={c:np.isin(d.seed,[s for s in CAL if condition_for(s)==c]) for c in CONDITIONS}
    ah=get_heads(d);raw=any_head(ah,len(d));empty=np.zeros(len(d),bool);support=V28.supported(d)
    rawstats=summary_counts(d,raw,ah,empty,ys,cond)
    result={}
    for mode in MODES:
        k=int((base["v23a"]&normal).sum()) if mode=="matched" else int(CAPS[mode]*normal.sum())
        groups=groups_for(d,normal,mode,k);b=base["v36_"+mode]
        bf=any_head({h:d["baseline_"+h].to_numpy(bool)&b for h in V8.CAUSES},len(d))|any_head(typed,len(d))
        ref=summary_counts(d,b,{h:ah[h]&b for h in ATTACKS},bf,ys,cond)
        ref["unsupported"]=int((V21.notify(d,V21.confirm(d,b))&~support).sum())
        candidates=[]
        for bn in BASES:
            for family in FAMILIES:
                preserve=family.startswith("preserve")
                fixed=base[bn]|policy|(raw if preserve else empty)
                if any(int(fixed[ix].sum())>lim for _,ix,lim in groups):continue
                rescue=family.endswith("rescue")
                for share in RESCUE_SHARES if rescue else (0.,):
                    ac,fc=rescue_cuts(fixed,learn,groups,share) if rescue else (1.,1.)
                    par=dict(base=bn,preserve=preserve,attack_rescue=ac,fault_rescue=fc)
                    al=union_alarm(base[bn],raw,policy,learn,par)
                    assert all(int(al[ix].sum())<=lim for _,ix,lim in groups)
                    for rate in CAUSE_RATES:
                        for frate in FAULT_RATES:
                            cc,ft=cause_cuts(d,al,ah,learn,cond,rate,frate)
                            q={**par,"class_cuts":cc,"fault_cut":ft}
                            heads,fa,tc=classify(d,al,ah,learn,typed,q)
                            z=summary_counts(d,al,heads,fa,ys,cond)
                            z.update(params=q,family=family,deficit=V38.deficits(z,ref,rawstats))
                            candidates.append(z)
        # If every frozen generic base exceeds budget, explicitly
        # record infeasibility rather than silently relaxing constraints.
        if not candidates:
            result[mode]=dict(budget=k,base=ref,raw=rawstats,trial=None,quality=None,preserve=None,selected=None,
                eligible=0,candidates=0,variants={})
            continue
        variants={}
        for z in candidates:
            h=z["family"]
            if h not in variants or fit_rank(z)>fit_rank(variants[h]):variants[h]=z
        trial=max(candidates,key=fit_rank)
        quality=max(candidates,key=lambda z:(z["tp"],z["typed_attack_tp"],z["typed_fault_tp"],-z["fp"]))
        pr=[z for z in candidates if z["params"]["preserve"]]
        preserve=max(pr,key=fit_rank) if pr else None
        eligible=[]
        for z in candidates:
            if z["deficit"] or z["fp"]>ref["fp"] or any(z["conditions"][c]["fp"]>ref["conditions"][c]["fp"] for c in CONDITIONS):continue
            if z["fault_only_as_attack"]>rawstats["fault_only_as_attack"]+int(.002*(ys["fault"]&~ys["attack"]).sum()):continue
            if z["attack_only_as_fault"]>ref["attack_only_as_fault"]:continue
            par=z["params"];al=union_alarm(base[par["base"]],raw,policy,learn,par)
            z["unsupported"]=int((V21.notify(d,V21.confirm(d,al))&~support).sum())
            if z["unsupported"]<=ref["unsupported"]:eligible.append(z)
        result[mode]=dict(budget=k,base=ref,raw=rawstats,trial=trial,quality=quality,preserve=preserve,
            selected=max(eligible,key=fit_rank) if eligible else None,eligible=len(eligible),candidates=len(candidates),
            variants=variants,group_budgets={h:{"normal":len(ix),"fp":lim} for h,ix,lim in groups})
    out.mkdir(parents=True,exist_ok=True)
    (out/"calibration.json").write_text(json.dumps(dict(cal=list(CAL),cert=list(CERT),test=list(TEST),dev=list(DEV),hashes=hashes,selection=result,worlds=ms),indent=2))
    print("V39_CAL",json.dumps(result),flush=True)
def evaluate(path,s,c,model,cal,reference,refcal,prevcal,v28cal,flatref,attribution,out):
    d,m=load(path,s,c);a,f,baselines,typed,hashes=V38.sources(d,m,model,reference,refcal,prevcal,v28cal,flatref)
    learn,lh=learned(d,m,attribution);hashes={**hashes,"attribution":lh}
    cp=cal/"calibration.json";r=json.loads(cp.read_text())
    assert r["hashes"]==hashes and r["cal"]==list(CAL) and r["test"]==list(TEST) and r["cert"]==list(CERT)
    ys=labels(d);normal=~ys["any"];support=V28.supported(d);ah=get_heads(d);raw=any_head(ah,len(d))
    policy=d.policy_warning.to_numpy(bool);empty=np.zeros(len(d),bool)
    e,truth=V28.read_edges(path,m);edge=V28.edge_hold(e,3)
    assert P.confusion(truth.failed.eq(1).to_numpy(),edge)==m["edge"]["retention_options"]["3"]
    oldfault={h:d["baseline_"+h].to_numpy(bool) for h in V8.CAUSES}
    # Each tuple is generic alarm, emitted attack heads, explicit
    # technical channel, typed entity channels, and emitted node union.
    arms={}
    for h,al in baselines.items():
        heads={k:v&al for k,v in ah.items()}
        ft=any_head({k:v&al for k,v in oldfault.items()},len(d))|any_head(typed,len(d))
        arms[h]=(al,heads,ft,typed,al|any_head(typed,len(d)))
    arms["frozen_attack_only"]=(raw,ah,empty,{},raw)
    v20=d.baseline_decision.ne(0).to_numpy(bool)
    arms["v20_frozen"]=(v20,ah,any_head(oldfault,len(d)),{},v20)
    # Unconstrained OR is deliberately reported even if it breaks budget.
    strict=baselines["v36_strict"];al=raw|strict
    arms["unbounded_preserve"]=(al,ah,any_head(typed,len(d)),typed,al|any_head(typed,len(d)))

    # A pure gating control retains generic V36 decisions, and only
    # emits frozen type evidence inside those decisions.
    for mode in MODES:
        al=baselines["v36_"+mode]
        arms[mode+"_gated_control"]=(al,{k:v&al for k,v in ah.items()},
            (any_head(oldfault,len(d))|any_head(typed,len(d)))&al,{k:v&al for k,v in typed.items()},al)
    for mode,z in r["selection"].items():
        variants={h:z[h] for h in ("trial","quality","preserve","selected")}
        variants.update({"variant_"+k:v for k,v in z["variants"].items()})
        for h,spec in variants.items():
            if spec is None:continue
            par=spec["params"];al=union_alarm(baselines[par["base"]],raw,policy,learn,par)
            ha,fa,tc=classify(d,al,ah,learn,typed,par)
            if par["preserve"]:assert all(np.all(~ah[k]|ha[k]) for k in ATTACKS)
            arms[mode+"_"+h]=(al,ha,fa,tc,al)
            if h=="trial":
                base=baselines[par["base"]]|policy|(raw if par["preserve"] else empty)
                heads,ff,tt=classify(d,base,ah,learn,typed,par)
                arms[mode+"_ablate_rescue"]=(base,heads,ff,tt,base)
                arms[mode+"_ablate_attribution"]=(al,{k:v&al for k,v in ah.items()},
                    (any_head(oldfault,len(d))|any_head(typed,len(d)))&al,{k:v&al for k,v in typed.items()},al)
    res=dict(seed=s,condition=c,hashes=hashes,calibration=V9.sha(cp),selection=r["selection"],
        normal=int(normal.sum()),fault=int(ys["fault"].sum()),attack=int(ys["attack"].sum()),anomaly=int(ys["any"].sum()),
        fault_only=int((ys["fault"]&~ys["attack"]).sum()),attack_only=int((ys["attack"]&~ys["fault"]).sum()),
        nonattack=int((~ys["attack"]).sum()),nonfault=int((~ys["fault"]).sum()),
        class_total={h:int(d.attack.eq(h).sum()) for h in ATTACKS},arms={},edge=P.confusion(truth.failed.eq(1).to_numpy(),edge))
    for name,(al,heads,fa,tc,em) in arms.items():
        q=summary_counts(d,al,heads,fa,ys,{c:np.ones(len(d),bool)});del q["conditions"]
        er=V28.correlate_for_evaluation(d,e,edge,al,tc)
        # Also evaluate strictly typed fault-channel coverage, not
        # crediting generic attack alarms as technical diagnosis.
        fr=V28.correlate_for_evaluation(d,e,edge,fa,tc)
        aa=any_head(heads,len(d))
        sent=V21.notify(d,V21.confirm(d,al));emitted=V21.notify(d,V21.confirm(d,em))
        q.update(emitted_fp=int((em&normal).sum()),unsupported=int((sent&~support).sum()),
            emitted_unsupported=int((emitted&~support).sum()),coverage=sum(v["union_hits"] for v in er),
            typed_fault_coverage=sum(v["union_hits"] for v in fr),episodes=sum(v["union_detected"] for v in er),episode_total=len(er),
            attack_episodes=0,attack_episode_total=0,correct_attack_episodes=0,generic_attack_episodes=0,
            frozen_head_lost=sum(int((ah[h]&~heads.get(h,empty)).sum()) for h in ATTACKS),
            attack_class_fp={h:int((heads.get(h,empty)&~d.attack.eq(h).to_numpy()).sum()) for h in ATTACKS},
            by_fault={h:dict(tp=int((al&d.fault.eq(h).to_numpy()).sum()),total=int(d.fault.eq(h).sum())) for h in sorted(set(d.fault)-{"none"})})
        for (_,_,_,h),g in d[d.attack.ne("normal")].groupby(["seed","nid","episode","attack"],sort=False):
            ix=g.index.to_numpy();q["attack_episode_total"]+=1
            q["attack_episodes"]+=int(aa[ix].any())
            q["generic_attack_episodes"]+=int(al[ix].any())
            q["correct_attack_episodes"]+=int(heads.get(h,empty)[ix].any())
        res["arms"][name]=q
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("V39_WORLD",s,c,json.dumps({h:{k:v[k] for k in ("attack_tp","typed_attack_tp","fault_tp","fp","emitted_fp")} for h,v in res["arms"].items()}),flush=True)

def aggregate(root,out):
    table=[];classes=[];faults=[];deltas=[];risk=[];worlds=[];edges=[]
    metric={"recall":("tp","anomaly"),"attack_recall":("attack_tp","attack"),"technical_recall":("fault_tp","fault"),
        "typed_attack_recall":("typed_attack_tp","attack"),"typed_fault_recall":("typed_fault_tp","fault"),
        "fpr":("fp","normal"),"all_node_fpr":("emitted_fp","normal"),"coverage":("coverage","fault"),
        "typed_fault_coverage":("typed_fault_coverage","fault"),"fault_episode_recall":("episodes","episode_total"),
        "generic_attack_episode_recall":("generic_attack_episodes","attack_episode_total"),"attack_episode_recall":("attack_episodes","attack_episode_total"),"correct_attack_episode_recall":("correct_attack_episodes","attack_episode_total"),
        "attack_channel_fpr":("attack_channel_fp","nonattack"),"fault_channel_fpr":("fault_channel_fp","nonfault"),
        "fault_only_as_attack_rate":("fault_only_as_attack","fault_only"),"attack_only_as_fault_rate":("attack_only_as_fault","attack_only")}
    sel=None;manifest=None
    for splitname in ("test","cert"):
        for c in CONDITIONS:
            seeds=list(TEST) if splitname=="test" else [s for s in CERT if condition_for(s)==c]
            rr=[json.loads((root/f"v39-result-{s}-{c}"/"summary.json").read_text()) for s in seeds]
            assert [v["seed"] for v in rr]==seeds and all(v["condition"]==c for v in rr)
            if sel is None:sel=rr[0]["selection"];manifest=(rr[0]["calibration"],rr[0]["hashes"])
            assert all(v["selection"]==sel and (v["calibration"],v["hashes"])==manifest for v in rr)
            ec={k:sum(v["edge"][k] for v in rr) for k in ("tp","fp","tn","fn")}
            edges.append(dict(split=splitname,condition=c,**ec,recall=ec["tp"]/(ec["tp"]+ec["fn"]),fpr=ec["fp"]/(ec["fp"]+ec["tn"])))
            rng=np.random.default_rng(127401)
            ix=np.concatenate([rng.choice([i for i,s in enumerate(seeds) if index(s)%6==j],size=(10000,2),replace=True) for j in range(6)],axis=1)
            arrays={}
            for name in rr[0]["arms"]:
                assert all(name in v["arms"] for v in rr)
                z=dict(split=splitname,condition=c,arm=name);arrays[name]={}
                for key,(num,den) in metric.items():
                    a=np.array([v["arms"][name][num] for v in rr])
                    n=np.array([v[den] if den in v else v["arms"][name][den] for v in rr])
                    z[num]=int(a.sum());z[key]=float(a.sum()/n.sum()) if n.sum() else None
                    arrays[name][key]=(a,n)
                for k in ("unsupported","emitted_unsupported","frozen_head_lost"):z[k]=sum(v["arms"][name][k] for v in rr)
                a,n=arrays[name]["all_node_fpr"];rates=a/n
                z.update(worst_world_fpr=float(rates.max()),worlds_over_target=int((rates>TARGET).sum()))
                worlds.extend(dict(split=splitname,condition=c,arm=name,seed=s,fp=int(f),normal=int(nn),fpr=float(rate)) for s,f,nn,rate in zip(seeds,a,n,rates))
                if splitname=="cert":
                    upper=float(np.quantile(a[ix].sum(axis=1)/n[ix].sum(axis=1),.975))
                    risk.append(dict(condition=c,arm=name,fpr=z["all_node_fpr"],upper975=upper,screen_pass=upper<=TARGET,worlds_over_target=z["worlds_over_target"]))
                    continue
                table.append(z)
                for h in ATTACKS:
                    n=sum(v["class_total"][h] for v in rr);a=sum(v["arms"][name]["class_tp"][h] for v in rr)
                    fp=sum(v["arms"][name]["attack_class_fp"][h] for v in rr)
                    classes.append(dict(condition=c,arm=name,kind=h,tp=a,total=n,fp=fp,recall=a/n if n else None))
                for h in sorted(set().union(*(v["arms"][name]["by_fault"] for v in rr))):
                    v=[w["arms"][name]["by_fault"].get(h,dict(tp=0,total=0)) for w in rr]
                    a=sum(w["tp"] for w in v);n=sum(w["total"] for w in v)
                    faults.append(dict(condition=c,arm=name,kind=h,tp=a,total=n,recall=a/n))
            if splitname=="test":
                for mode in MODES:
                    for h in ("trial","quality","preserve","selected"):
                        name=mode+"_"+h
                        if name not in arrays:continue
                        for base in ("v36_"+mode,"v23a","frozen_attack_only",mode+"_gated_control")+( (mode+"_ablate_rescue",mode+"_ablate_attribution") if h=="trial" else () ):
                            for key in ("recall","attack_recall","technical_recall","typed_attack_recall","typed_fault_recall","coverage","all_node_fpr","fpr"):
                                a,n=arrays[name][key];b,nn=arrays[base][key];np.testing.assert_array_equal(n,nn)
                                boot=(a[ix].sum(axis=1)-b[ix].sum(axis=1))/n[ix].sum(axis=1)
                                deltas.append(dict(condition=c,arm=name,reference=base,metric=key,delta_pp=float(100*(a.sum()-b.sum())/n.sum()),ci95=(100*np.quantile(boot,[.025,.975])).tolist()))
    out.mkdir(parents=True,exist_ok=True)
    for name,v in (("architecture",table),("by_attack",classes),("by_fault",faults),("paired_deltas",deltas),("risk",risk),("world_fpr",worlds),("edge",edges)):
        pd.DataFrame(v).to_csv(out/(name+".csv"),index=False)
    (out/"selection.json").write_text(json.dumps(sel,indent=2))
    print("V39_EDGES",json.dumps(edges),flush=True)
    print("V39_RESULTS",json.dumps(table),flush=True)
    print("V39_ATTACKS",json.dumps(classes),flush=True)
    print("V39_DELTAS",json.dumps(deltas),flush=True)
    print("V39_RISK",json.dumps(risk),flush=True)
    print("V39_SELECTION",json.dumps(sel),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("world","prepare","fit","calibrate","evaluate","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=CONDITIONS)
    for k in ("input","model","evidence","previous","calibration","reference","reference-calibration","previous-calibration","v28-calibration","flatref","attribution","out"):p.add_argument("--"+k,type=Path)
    a=p.parse_args()
    if a.mode=="world":world(a.seed,a.condition,a.out)
    elif a.mode=="prepare":prepare(a.input,a.seed,a.condition,a.model,a.evidence,a.previous,a.calibration,a.out)
    elif a.mode=="fit":fit(a.input,a.out)
    elif a.mode=="calibrate":calibrate(a.input,a.model,a.reference,a.reference_calibration,a.previous_calibration,a.v28_calibration,a.flatref,a.attribution,a.out)
    elif a.mode=="evaluate":evaluate(a.input,a.seed,a.condition,a.model,a.calibration,a.reference,a.reference_calibration,a.previous_calibration,a.v28_calibration,a.flatref,a.attribution,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
