"""V37: cross-fitted tail mining and independent risk validation.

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
from . import tail_mining as TM
from .network import Topology

TRAIN=()
CAL=tuple(range(125101,125125))
TEST=tuple(range(125201,125213))
CERT=tuple(range(125301,125325))
CONDITIONS=V22.CONDITIONS
ARMS=("flat","parallel","hierarchical")
STRUCTURES=("separate","joint")
CAPACITIES=(180,450)
DEV=V36.CAL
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
        d,m=load(root/f"v37-{split(s)}-{s}-{c}",s,c)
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








# Reuse V34/V35 veto models and original rescue; only one branch
# is executed per window. New rescue uses additional DEV labels.
STAGES=V34.STAGES
EXTRA=V34.EXTRA
FRACTIONS=(.8,1.,1.4,1.7)
RESERVES=(.10,.30,.50)
LOWS=(.90,.98)
BUDGET_SLACK=(.90,1.)
VARIANTS=("flat","flat_hard","dev","v36dev","v35dev","v34dev","v33dev")
TARGET=.0003
ROBUST_POOLED=.00023
ROBUST_CONDITION=.00025
ROBUST_WORLD=.00045

def old_models(root,m):
    return V36.load_models(root/"v36",m,root)


def fit(root,out,capacity,flatref):
    d,ms=V36.load_split(root,DEV);cols=ms[0]["columns"]
    p36,p35,p34,p33,old,flat,hashes=old_models(flatref,ms[0])
    x=d[cols].to_numpy(np.float32);ys=labels(d);seed=d.seed.to_numpy()
    stage=capacity;s=V33.stage_model(old,flat,stage).predict_proba(x)[:,1]
    normal=~ys["any"];q=V33.router_inputs(x,s)
    ix=((s>.02)&(s<=.99999))|V34.evidence(d)
    y=ys["any"];qx=q[ix];yy=y[ix];ss=seed[ix]
    base=np.zeros(len(yy),float)
    for k in DEV:
        for label in (False,True):
            mask=(ss==k)&(yy==label)
            assert mask.any()
            base[mask]=1/mask.sum()
    base*=len(base)/base.sum()
    norm_count={int(k):int((normal&(seed==k)).sum()) for k in DEV}
    first,second=TM.nested_mining(qx,yy,ss,base,norm_count,EXTRA[stage],DEV,estimator)
    models={}
    for name,ww in (("devbase",base),("mine1",TM.tail_weights(ss,yy,first,base,norm_count)),("mine2",TM.tail_weights(ss,yy,second,base,norm_count))):
        models[name]=estimator(EXTRA[stage]).fit(qx,yy,sample_weight=ww)
    cap=180 if stage==90 else 450
    fresh=estimator(cap-stage).fit(q,y,sample_weight=V32.focus(seed,y,s))
    stats={"initial_oof":TM.tail_summary(ss,yy,first,norm_count),"round1_nested_oof":TM.tail_summary(ss,yy,second,norm_count)}
    out.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(models=models,fresh=fresh,columns=cols),out/"model.joblib",compress=3)
    tr=dict(train=list(FIT_SEEDS),dev=list(DEV),cal=list(CAL),cert=list(CERT),test=list(TEST),columns=cols,capacity=stage,
        hashes=ms[0]["hashes"],v20_calibration_hash=ms[0]["calibration_hash"],model_hash=V9.sha(out/"model.joblib"),
        old_hashes=hashes,worlds=[dict(seed=m["seed"],hash=m["fusion_hash"]) for m in ms],rows=len(d),tail_stats=stats)
    (out/"training.json").write_text(json.dumps(tr,indent=2))
    print("V37_TAIL",stage,json.dumps(stats),flush=True)

def load_models(root,m,flatref):
    p36,p35,p34,p33,old,flat,oh=old_models(flatref,m)
    b={};hh={"old":oh}
    for stage in STAGES:
        k=str(stage);p=root/f"v37-model-{stage}";tr=json.loads((p/"training.json").read_text())
        assert tr["train"]==list(FIT_SEEDS) and tr["dev"]==list(DEV) and r["cert"]==list(CERT) and tr["cal"]==list(CAL) and tr["cert"]==list(CERT) and tr["test"]==list(TEST)
        assert tr["capacity"]==stage and tr["old_hashes"]==oh and tr["columns"]==m["columns"]
        assert tr["hashes"]==m["hashes"] and tr["v20_calibration_hash"]==m["calibration_hash"]
        assert tr["model_hash"]==V9.sha(p/"model.joblib")
        b[k]=joblib.load(p/"model.joblib");hh[k]=tr["model_hash"]
    return b,p36,p35,p34,p33,old,flat,hh


def full_scores(x,m,p36,p35,p34,old,flat,stage):
    s,us,vs,_=V36.full_scores(x,p36,p35,p34,old,flat,stage)
    q=V33.router_inputs(x,s)
    us.update({k:v.predict_proba(q)[:,1] for k,v in m["models"].items()})
    return s,us,{"old":vs["old"]},m["fresh"].predict_proba(q)[:,1]

def cascade_alarm(d,x,m,p36,p35,p34,old,flat,par):
    stage=par["stage"];s=V33.stage_model(old,flat,stage).predict_proba(x)[:,1]
    policy=d.policy_warning.to_numpy(bool);a,g1,g2=V34.routes(s,policy,V34.protected(d),V34.evidence(d),par)
    if g2.any():
        v=1-p34["models"]["veto"].predict_proba(V33.router_inputs(x[g2],s[g2]))[:,1]
        a[g2]&=~(v>par["veto_cut"])
    if g1.any():
        h=par["rescue"]
        rescue=p34["models"]["rescue"] if h=="old" else p36["rescue"] if h=="fault" else m["models"][h]
        u=rescue.predict_proba(V33.router_inputs(x[g1],s[g1]))[:,1]
        a[g1]|=u>par["rescue_cut"]
    return a,np.column_stack([g1,g2])

def strata(d,normal,cond):
    # Normal row indices, not oracle inputs to inference. Used CAL only.
    groups=[]
    for c,mask in cond.items():
        ix=np.flatnonzero(normal&mask)
        groups.append((c,ix,int(ROBUST_CONDITION*len(ix))))
    seed=d.seed.to_numpy()
    for s in CAL:
        ix=np.flatnonzero(normal&(seed==s))
        groups.append((str(s),ix,int(ROBUST_WORLD*len(ix))))
    return groups

def robust_flat_cut(s,normal,policy,budget,groups):
    cut=V31.cut_for(s,normal,policy,budget)
    for _,ix,k in groups:
        mandatory=int(policy[ix].sum())
        if mandatory>k:raise ValueError("mandatory policy exceeds robust stratum budget")
        cut=max(cut,float(V9.allowed_cut(s[ix][~policy[ix]],k-mandatory)))
    a=(s>cut)|policy
    assert int((a&normal).sum())<=budget
    assert all(int(a[ix].sum())<=k for _,ix,k in groups)
    return {"global":cut}

def tighten_rescue(a,g,u,v,normal,policy,protect,ev,s,par,groups):
    # Keep one global rescue threshold. Never tune to TEST seed or
    # condition. If post-veto primary alarms alone exceed a group cap,
    # this candidate is infeasible.
    base,g1,g2=V34.routes(s,policy,protect,ev,par)
    base&=~(g2&(v>par["veto_cut"]))
    cut=par["rescue_cut"]
    for _,ix,k in groups:
        remain=k-int(base[ix].sum())
        if remain<0:return None
        vals=u[ix][g1[ix]]
        if len(vals):cut=max(cut,float(V9.allowed_cut(vals,remain)))
    par={**par,"rescue_cut":cut}
    al=base|(g1&(u>cut))
    assert np.all(~al|a) and al[policy].all()
    assert all(int(al[ix].sum())<=k for _,ix,k in groups)
    return par,al,g

def robust_stats(al,groups):
    return max(float(al[ix].mean()) for h,ix,k in groups if h.isdigit())

def calibrate(root,hierarchy,model,reference,refcal,prevcal,v28cal,flatref,out):
    d,ms=load_split(root,CAL);b,p36,p35,p34,p33,old,flat,mhash=load_models(hierarchy,ms[0],flatref)
    ref,prior,typed,hashes=V30.frozen(d,ms[0],model,reference,refcal,prevcal,v28cal)
    ys=labels(d);normal=~ys["any"];policy=d.policy_warning.to_numpy(bool);ev=V34.evidence(d);protect=V34.protected(d)
    x=d[ms[0]["columns"]].to_numpy(np.float32)
    budgets={"matched":int((normal&ref).sum()),"strict":int(TARGET*normal.sum()),"robust":int(ROBUST_POOLED*normal.sum())}
    cond={c:np.isin(d.seed.to_numpy(),[s for s in CAL if condition_for(s)==c]) for c in CONDITIONS}
    groups=strata(d,normal,cond)
    den={c:{k:int((mask&ys[h]).sum()) for k,h in (("tp","any"),("fault_tp","fault"),("attack_tp","attack"))} for c,mask in cond.items()}
    support=V28.supported(d)
    fscore={k+"_"+h:m["models"][h].predict_proba(x)[:,1] for k,m in flat.items() for h in ("flat","flat_hard")}
    cs={str(stage):full_scores(x,b[str(stage)],p36[str(stage)],p35[str(stage)],p34[str(stage)],old,flat,stage) for stage in STAGES}
    for stage,cap in ((90,180),(180,450)):
        key=str(stage);q=V33.router_inputs(x,cs[key][0])
        fscore[str(cap)+"_dev"]=cs[key][3]
        for name,models in (("v36dev",p36),("v35dev",p35),("v34dev",p34),("v33dev",p33)):
            fscore[str(cap)+"_"+name]=models[key]["fresh"].predict_proba(q)[:,1]
        del q
    selections={};details=[]
    for budget,k in budgets.items():
        selections[budget]={};pool=[]
        for stage in STAGES:
            s,us,vs,_=cs[str(stage)];norm=s[normal&~policy]
            lows=np.unique(np.quantile(norm,LOWS));hi=1.
            for slack in BUDGET_SLACK:
                kk=max(int(k*slack),int((normal&policy).sum()))
                if kk>k:continue
                for frac in FRACTIONS:
                    bc=V31.cut_for(s,normal,policy,max(int(kk*frac),int((normal&policy).sum())))
                    for lo in lows:
                        for reserve in RESERVES:
                            for rescue,u in us.items():
                                for veto,v in vs.items():
                                    got=V34.fit_cuts(s,u,v,normal,policy,protect,ev,stage,kk,bc,float(lo),hi,reserve,False)
                                    if got is None:continue
                                    par,al,g,cost=got
                                    par.update(rescue=rescue,veto=veto)
                                    if budget=="robust":
                                        got=tighten_rescue(al,g,u,v,normal,policy,protect,ev,s,par,groups)
                                        if got is None:continue
                                        par,al,g=got
                                    z=V32.counts(d,al,ys,cond)
                                    z.update(name="cascade",params=par,mean_trees=cost,route_rate=float(g.any(axis=1).mean()),rescue_route=float(g[:,0].mean()),veto_route=float(g[:,1].mean()),worst_world_fpr=robust_stats(al,groups))
                                    pool.append(z)
            # Guaranteed feasible fallback with primary-only global
            # cut. It is counted as a diagnostic candidate, not success.
            if budget=="robust":
                bc=robust_flat_cut(s,normal,policy,k,groups)["global"]
                par=dict(stage=stage,base_cut=bc,lo=1.,hi=0.,evidence=False,rescue="old",veto="old",rescue_cut=1.,veto_cut=1.)
                al,g=V34.offline(s,us["old"],vs["old"],policy,protect,ev,par)
                z=V32.counts(d,al,ys,cond)
                z.update(name="cascade",params=par,mean_trees=stage,route_rate=0.,rescue_route=0.,veto_route=0.,worst_world_fpr=robust_stats(al,groups))
                pool.append(z)
            print("V37_GRID",budget,stage,len(pool),flush=True)
        for capacity in CAPACITIES:
            controls=[]
            for h in VARIANTS:
                name=str(capacity)+"_"+h;s=fscore[name]
                # Robust controls obey exactly the same group caps;
                # use global cut only, symmetric with cascade.
                for mode in (("global",) if budget=="robust" else V31.MODES):
                    par=robust_flat_cut(s,normal,policy,k,groups) if budget=="robust" else V31.thresholds(d,s,normal,policy,k,mode)
                    al=V31.alarm(d,s,par)
                    z=V32.counts(d,al,ys,cond);z.update(name=name,mode=mode,params=par,mean_trees=capacity,worst_world_fpr=robust_stats(al,groups))
                    controls.append(z)
            base=max(controls,key=V32.rank);basealarm=V31.alarm(d,fscore[base["name"]],base["params"])
            base["unsupported"]=int((V21.notify(d,V21.confirm(d,basealarm))&~support).sum())
            candidates=[dict(z) for z in pool if z["mean_trees"]<=capacity]
            assert candidates
            trial=max(candidates,key=V32.rank);eligible=[];efficient=[]
            variants={}
            for z in candidates:
                par=z["params"];key=par["rescue"]+"_"+par["veto"]
                if key not in variants or V32.rank(z)>V32.rank(variants[key]):variants[key]=z
            ids={id(v) for v in variants.values()}
            for z in candidates:
                strict=V32.dominates(z,base);trade=V34.near(z,base,den,capacity)
                if z is not trial and id(z) not in ids and not(strict or trade):continue
                par=z["params"];s,us,vs,_=cs[str(par["stage"])]
                al,_=V34.offline(s,us[par["rescue"]],vs[par["veto"]],policy,protect,ev,par)
                z["unsupported"]=int((V21.notify(d,V21.confirm(d,al))&~support).sum())
                if z["unsupported"]<=base["unsupported"]:
                    if strict:eligible.append(z)
                    if trade:efficient.append(z)
            selected=max(eligible,key=V32.rank) if eligible else None
            economy=max(efficient,key=V32.rank) if efficient else None
            selections[budget][str(capacity)]=dict(flat=base,trial=trial,selected=selected,economy=economy,eligible=len(eligible),efficient=len(efficient),candidates=len(candidates),variants=variants)
            details.extend(dict(budget=budget,capacity=capacity,**z) for z in candidates)
    out.mkdir(parents=True,exist_ok=True)
    res=dict(train=list(FIT_SEEDS),dev=list(DEV),cal=list(CAL),cert=list(CERT),test=list(TEST),model_hashes=mhash,frozen_hashes=hashes,budgets=budgets,
        group_budgets={h:dict(normal=len(ix),fp=k) for h,ix,k in groups},selected=selections,worlds=ms)
    (out/"calibration.json").write_text(json.dumps(res,indent=2))
    (out/"candidates.json").write_text(json.dumps(details))
    print("V37_CAL",json.dumps(dict(budgets=budgets,selected={k:{c:{h:v for h,v in z.items() if h!="variants"} for c,z in q.items()} for k,q in selections.items()})),flush=True)

def evaluate(path,s,c,hierarchy,model,cal,reference,refcal,prevcal,v28cal,flatref,out):
    d,m=load(path,s,c);b,p36,p35,p34,p33,old,flat,mhash=load_models(hierarchy,m,flatref)
    cp=cal/"calibration.json";r=json.loads(cp.read_text())
    assert r["model_hashes"]==mhash and r["test"]==list(TEST) and r["cal"]==list(CAL) and r["dev"]==list(DEV)
    ref,prior,typed,hashes=V30.frozen(d,m,model,reference,refcal,prevcal,v28cal);assert hashes==r["frozen_hashes"]
    ys=labels(d);normal=~ys["any"];support=V28.supported(d);policy=d.policy_warning.to_numpy(bool);ev=V34.evidence(d);protect=V34.protected(d)
    x=d[m["columns"]].to_numpy(np.float32)
    e,truth=V28.read_edges(path,m);edge=V28.edge_hold(e,3)
    assert P.confusion(truth.failed.eq(1).to_numpy(),edge)==m["edge"]["retention_options"]["3"]
    arms={"v23a":ref,"v28":prior};costs={}
    cs={str(stage):full_scores(x,b[str(stage)],p36[str(stage)],p35[str(stage)],p34[str(stage)],old,flat,stage) for stage in STAGES}
    for budget,bycap in r["selected"].items():
        for k,z in bycap.items():
            for h in ("flat","trial","selected","economy"):
                arm=budget+"_"+k+"_cal_"+h
                spec=z[h] if z[h] is not None else z["flat"]
                if spec["name"]=="cascade":
                    par=spec["params"];stage=par["stage"];key=str(stage);mm=b[key]
                    (al,g),elapsed=V32.timed(lambda:cascade_alarm(d,x,mm,p36[key],p35[key],p34[key],old,flat,par))
                    ss,us,vs,_=cs[key];aa,gg=V34.offline(ss,us[par["rescue"]],vs[par["veto"]],policy,protect,ev,par)
                    np.testing.assert_array_equal(al,aa);np.testing.assert_array_equal(g,gg)
                    trees=V34.tree_total(stage,len(d),g)
                    if h=="trial":
                        for mode in ("base","rescue","veto"):
                            a0,_=V34.offline(ss,us[par["rescue"]],vs[par["veto"]],policy,protect,ev,par,mode)
                            arms[budget+"_"+k+"_ablate_"+mode]=a0
                else:
                    cap,h0=spec["name"].split("_",1)
                    if h0 in ("dev","v36dev","v35dev","v34dev","v33dev"):
                        stage=90 if cap=="180" else 180
                        fresh={"dev":b,"v36dev":p36,"v35dev":p35,"v34dev":p34,"v33dev":p33}[h0][str(stage)]["fresh"]
                        def fn():
                            ss=V33.stage_model(old,flat,stage).predict_proba(x)[:,1]
                            score=fresh.predict_proba(V33.router_inputs(x,ss))[:,1]
                            return V31.alarm(d,score,spec["params"]),np.zeros((len(d),2),bool)
                    else:
                        fm=flat[cap]["models"][h0]
                        def fn():return V31.alarm(d,fm.predict_proba(x)[:,1],spec["params"]),np.zeros((len(d),2),bool)
                    (al,g),elapsed=V32.timed(fn);trees=int(cap)*len(d)
                arms[arm]=al;costs[arm]=dict(trees=trees,routed=int(g.any(axis=1).sum()),rescue_routed=int(g[:,0].sum()),veto_routed=int(g[:,1].sum()),seconds=elapsed,rows=len(d))
            for variant,spec in z["variants"].items():
                par=spec["params"];ss,us,vs,_=cs[str(par["stage"])]
                al,_=V34.offline(ss,us[par["rescue"]],vs[par["veto"]],policy,protect,ev,par)
                arms[budget+"_"+k+"_variant_"+variant]=al
    prevcp=flatref/"v36-calibration"/"calibration.json";prior36=json.loads(prevcp.read_text())
    assert prior36["cal"]==list(V36.CAL) and prior36["test"]==list(V36.TEST)
    assert prior36["model_hashes"]==mhash["old"]
    for budget,bycap in prior36["selected"].items():
        for k,z in bycap.items():
            arm=budget+"_"+k+"_v36";par=z["trial"]["params"];stage=par["stage"]
            (al,g),elapsed=V32.timed(lambda:V36.cascade_alarm(d,x,p36[str(stage)],p35[str(stage)],p34[str(stage)],old,flat,par))
            arms[arm]=al;costs[arm]=dict(trees=V34.tree_total(stage,len(d),g),routed=int(g.any(axis=1).sum()),rescue_routed=int(g[:,0].sum()),veto_routed=int(g[:,1].sum()),seconds=elapsed,rows=len(d))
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
    print("V37_WORLD",s,c,json.dumps({h:{k:v[k] for k in ("fault_tp","fp","coverage")} for h,v in res["arms"].items() if "_cal_" in h}),flush=True)
def aggregate(root,out):
    table=[];delta=[];faults=[];costtable=[];worldtable=[]
    metric={"recall":"tp","fpr":"fp","technical_recall":"fault_tp","attack_recall":"attack_tp",
        "all_node_fpr":"emitted_fp","matched_coverage":"coverage","episode_recall":"episodes"}
    denom={"recall":"anomaly","fpr":"normal","technical_recall":"fault","attack_recall":"attack",
        "all_node_fpr":"normal","matched_coverage":"fault","episode_recall":"episode_total"}
    for c in CONDITIONS:
        rr=[json.loads((root/f"v37-result-{s}-{c}"/"summary.json").read_text()) for s in TEST]
        assert [x["seed"] for x in rr]==list(TEST) and all(x["condition"]==c for x in rr)
        for k in ("model","calibration","frozen"):assert all(x[k]==rr[0][k] for x in rr)
        assert all(x["selection"]==rr[0]["selection"] for x in rr)
        names=list(rr[0]["arms"])
        rng=np.random.default_rng(125401)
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
                z.update(mean_trees=sum(v["trees"] for v in cs)/n,route_rate=sum(v["routed"] for v in cs)/n,rescue_route=sum(v["rescue_routed"] for v in cs)/n,veto_route=sum(v["veto_routed"] for v in cs)/n,
                    inference_us=1e6*sum(v["seconds"] for v in cs)/n)
                costtable.append(dict(condition=c,arm=name,**{k:z[k] for k in ("mean_trees","route_rate","rescue_route","veto_route","inference_us")}))
            rates=np.array([v["arms"][name]["fp"]/v["normal"] for v in rr])
            z.update(worst_world_fpr=float(rates.max()),world_fpr_mean=float(rates.mean()),
                world_fpr_sd=float(rates.std(ddof=1)),worlds_over_target=int((rates>TARGET).sum()))
            worldtable.extend(dict(condition=c,arm=name,seed=v["seed"],fp=v["arms"][name]["fp"],normal=v["normal"],fpr=float(rate)) for v,rate in zip(rr,rates))
            table.append(z)
            for h in sorted(set().union(*(x["arms"][name]["by_fault"] for x in rr))):
                vals=[x["arms"][name]["by_fault"].get(h,dict(tp=0,total=0)) for x in rr]
                tp=sum(v["tp"] for v in vals);n=sum(v["total"] for v in vals)
                faults.append(dict(condition=c,arm=name,kind=h,tp=tp,total=n,recall=tp/n))
        pairs=[]
        for budget in BUDGETS:
            for capacity in CAPACITIES:
                k=budget+"_"+str(capacity)+"_cal_"
                pairs.extend([("trial_vs_flat",k+"trial",k+"flat"),("selected_vs_flat",k+"selected",k+"flat"),("economy_vs_flat",k+"economy",k+"flat")])
                for mode in ("base","rescue","veto"):pairs.append(("ablation_"+mode,k+"trial",budget+"_"+str(capacity)+"_ablate_"+mode))
                pairs.extend([("vs_v23a",k+"trial","v23a"),("vs_v28",k+"trial","v28"),("vs_v36",k+"trial",("strict" if budget=="robust" else budget)+"_"+str(capacity)+"_v35")])
        for hyp,a,b in pairs:
            for h in metric:
                x,n=arrays[a][h];y,ny=arrays[b][h];np.testing.assert_array_equal(n,ny)
                boot=(x[ix].sum(axis=1)-y[ix].sum(axis=1))/n[ix].sum(axis=1)
                delta.append(dict(condition=c,hypothesis=hyp,arm=a,reference=b,metric=h,delta_pp=float(100*(x.sum()-y.sum())/n.sum()),ci95=(100*np.quantile(boot,[.025,.975])).tolist()))
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("architecture",table),("paired_deltas",delta),("by_fault",faults),("costs",costtable),("world_fpr",worldtable)):pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    (out/"summary.json").write_text(json.dumps(dict(table=table,paired_deltas=delta,by_fault=faults),indent=2))

    cert=[]
    for c in CONDITIONS:
        seeds=[s for s in CERT if condition_for(s)==c]
        cr=[json.loads((root/f"v37-result-{s}-{c}"/"summary.json").read_text()) for s in seeds]
        assert [x["seed"] for x in cr]==seeds and all(x["condition"]==c for x in cr)
        for x in cr:
            for k in ("model","calibration","frozen","selection"):assert x[k]==rr[0][k]
        rng=np.random.default_rng(125501)
        ix=np.concatenate([rng.choice([i for i,s in enumerate(seeds) if index(s)%6==j],size=(10000,2),replace=True) for j in range(6)],axis=1)
        n=np.array([v["normal"] for v in cr])
        for name in cr[0]["arms"]:
            if "_cal_" not in name:continue
            f=np.array([v["arms"][name]["fp"] for v in cr])
            rate=float(f.sum()/n.sum());upper=float(np.quantile(f[ix].sum(axis=1)/n[ix].sum(axis=1),.975))
            cert.append(dict(condition=c,arm=name,fpr=rate,upper975=upper,worlds_over_target=int((f/n>TARGET).sum()),worlds=len(cr),screen_pass=bool(upper<=TARGET)))
    pd.DataFrame(cert).to_csv(out/"independent_risk_screen.csv",index=False)
    print("V37_CERT",json.dumps(cert),flush=True)
    sel=rr[0]["selection"]
    (out/"selection.json").write_text(json.dumps(sel,indent=2))
    print("V37_RESULTS",json.dumps([z for z in table if "_cal_" in z["arm"] or "_ablate_" in z["arm"] or z["arm"].endswith("_v36") or z["arm"] in ("v23a","v28")]),flush=True)
    print("V37_DELTAS",json.dumps([z for z in delta if z["hypothesis"]!="diagnostic" and z["metric"] in ("recall","technical_recall","attack_recall","fpr","matched_coverage","all_node_fpr")]),flush=True)
    print("V37_SELECTION",json.dumps({k:{c:{h:v for h,v in z.items() if h!="variants"} for c,z in q.items()} for k,q in sel.items()}),flush=True)
    print("V37_BY_FAULT",json.dumps([z for z in faults if z["arm"].endswith("_cal_trial") or z["arm"].endswith("_cal_flat") or z["arm"].endswith("_v36")]),flush=True)
    print("V37_VARIANTS",json.dumps([z for z in table if "_variant_" in z["arm"]]),flush=True)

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
