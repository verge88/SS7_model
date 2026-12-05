"""V28: entity-aware technical correlation, independent typed channels.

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
from .network import Topology

TRAIN=()
CAL=tuple(range(116101,116125))
TEST=tuple(range(116201,116213))
CONDITIONS=V22.CONDITIONS
ARMS=("baseline","v27","technical_trial","candidate")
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
        d,m=load(root/f"v28-{split(s)}-{s}-{c}",s,c)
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

def target(d,h):
    if h=="any":return V2.any_label(d)
    if h=="fault":return d.fault.ne("none").to_numpy()
    return d.fault.eq(h).to_numpy()

def trained(root,m):
    return V26.trained(root,m)

def predict(d,b):
    return V26.predict(d,b)

def previous_params(root,model,tr):
    cp=root/"calibration.json"
    c=json.loads(cp.read_text())
    assert c["training_hash"]==V9.sha(model/"training.json") and c["model_hash"]==tr["model_hash"]
    assert c["train"]==list(V27.TRAIN) and c["cal"]==list(V27.CAL) and c["test"]==list(V27.TEST)
    assert c["reference_hashes"]==tr["reference_hashes"] and c["trial"] is not None
    par=c["trial"]["params"]
    assert par=={"cuts":{"fault":0.9967745065672029,"link_failure":0.999534421075534,
        "service_config_fault":0.999931558693122,"report_freeze":0.9998347946436571},"policy_windows":0,"veto_cut":0.5}
    assert c["edge_window"]==3
    return par,V9.sha(cp),c["type_cuts"]

def raw_heads(d):return {h:d["baseline_"+h].to_numpy(bool) for h in V8.HEADS}
def policy_mask(d,keep_report):
    a=d.policy_warning.to_numpy(bool)
    return a|d.report_warning.to_numpy(bool) if keep_report else a

def alert(d,s,params):
    return (s>params["cut"])|policy_mask(d,params["keep_report"])

def supported(d):
    # For evaluation only, identical 3-window strict support semantics
    # to V21; never used in feature construction or runtime decision.
    res=np.zeros(len(d),bool)
    for col,key,negative in (("attack","episode","normal"),("fault","fault_episode","none")):
        ids=d[key].to_numpy();k=d[col].to_numpy()
        v=V21.confirm(d,d[col].ne(negative))
        v[2:]&=(ids[2:]==ids[1:-1])&(ids[1:-1]==ids[:-2])&(k[2:]==k[1:-1])&(k[1:-1]==k[:-2])
        res|=v
    return res

def assess(d,alarm,y,support):
    # Each new decision has a composite generic channel. Thus its
    # same-channel and any-union policies coincide by construction.
    sent=V21.notify(d,V21.confirm(d,alarm))
    raw=P.confusion(y,alarm)
    rows=[]
    for s,g in d.groupby("seed",sort=False):
        ix=g.index.to_numpy();days=g.t.nunique()/2880
        fp=int((alarm[ix]&~y[ix]).sum())
        unsupported=int((sent[ix]&~support[ix]).sum())
        rows.append(dict(seed=int(s),days=days,fp=fp,unsupported=unsupported,
            raw_per_day=fp/days,unsupported_per_day=unsupported/days))
    return dict(raw=raw,recall=raw["tp"]/(raw["tp"]+raw["fn"]),fpr=raw["fp"]/(raw["fp"]+raw["tn"]),
        fp=raw["fp"],unsupported=sum(x["unsupported"] for x in rows),worlds=rows)

def policy_recent(d,w):
    # A sampled agreement is not a full audit. Retention bounded to w
    # contiguous windows, no future evidence, reset at node or seed change.
    a=d.policy_warning.to_numpy(bool)
    if w==0:return np.zeros(len(d),bool)
    return d.policy_warning.groupby([d.seed,d.nid],sort=False).transform(
        lambda z:z.rolling(w,min_periods=1).max()).to_numpy(bool)

def protected(d):
    return np.logical_or.reduce([d["baseline_"+h].to_numpy(bool) for h in V3.ATTACKS]) | d.policy_warning.to_numpy(bool) | d.report_warning.to_numpy(bool)

def recent(d,x,w):
    """Causal retention, reset on missing timestamp, node or seed."""
    x=pd.Series(np.asarray(x,bool),index=d.index)
    boundary=d.seed.ne(d.seed.shift())|d.nid.ne(d.nid.shift())|d.t.diff().ne(1)
    if w<=1:return x.to_numpy()
    return x.groupby(boundary.cumsum(),sort=False).transform(lambda z:z.rolling(w,min_periods=1).max()).to_numpy(bool)

def typed_channel(d,s,h,par):
    q=s[h]>par["cut"]
    if h=="service_config_fault":
        # Strong ML evidence or explicit audit mismatch. Weak ML rescue
        # requires a recent independently observed mismatch. A matching
        # sample is not a complete audit; retention remains bounded.
        q=q|d.policy_warning.to_numpy(bool)
        if par["history"]>1:
            q|=recent(d,d.policy_warning,par["history"])&(s[h]>par["weak"])
    elif h=="report_freeze" and par["history"]>1:
        q|=recent(d,d.report_warning,par["history"])&(s[h]>par["weak"])
    elif h=="link_failure" and par["history"]>1:
        # Physical evidence used as corroboration, not automatic ownership.
        q|=recent(d,d.obs_health_edge_down_fraction.gt(0),par["history"])&(s[h]>par["weak"])
    return q

def apply(d,old,par0,s,params,prior):
    base=V27.apply(d,old,par0,s,prior)
    if params is None:return base
    strength=np.maximum.reduce([s[h] for h in CHANNELS])
    # Never suppress an alarm backed by an original attack head or
    # independent policy/report evidence.
    veto=(~protected(d))&(s["any"]<params["veto"])&(strength<params["veto"])
    rescue=np.logical_or.reduce([typed_channel(d,s,h,params["channels"][h]) for h in TYPED])
    return (base&~veto)|rescue

def fault_report(d,al):
    attack=d.attack.ne("normal").to_numpy();fault=d.fault.ne("none").to_numpy()
    out=dict(technical=P.confusion(fault,al),attack=P.confusion(attack,al),
        fault_only=P.confusion(fault&~attack,al),attack_only=P.confusion(attack&~fault,al),
        by_fault={})
    for h in sorted(set(d.fault)-{"none"}):
        y=d.fault.eq(h).to_numpy()
        out["by_fault"][h]=dict(tp=int((al&y).sum()),total=int(y.sum()))
    # These are generic detection rates; specialist precision is separate.
    return out

def typed_options(d,s,h,base,oldcut,y):
    # Choose candidates using CAL only; all non-target observations
    # count against typed attribution. No edge truth in node decisions.
    yy=target(d,h)
    ref=s[h]>oldcut
    ref_fp=int((ref&~yy).sum())
    normal=~y&~base
    cuts={1.,float(oldcut),.95,.99,.995,.999,.9999}
    for k in (0,2,5,10,20,40,80):
        cuts.add(float(V9.allowed_cut(s[h][normal],k)))
    opts=[]
    for cut in sorted(cuts):
        for history in (1,3,5,8):
            for weak in (.5,.9,.98):
                if history==1 and weak!=.5:continue
                par=dict(cut=cut,history=history,weak=weak)
                q=typed_channel(d,s,h,par)
                tp=int((q&yy).sum());fp=int((q&~yy).sum())
                if fp>ref_fp:continue
                new=int((q&normal).sum())
                gain=int((q&yy&~base).sum())
                opts.append(dict(params=par,tp=tp,fp=fp,new_normal=new,gain=gain))
    # Keep alternatives along the normal-FP/gain frontier. Preserve a
    # high precision option and the frozen prior typed threshold.
    opts.sort(key=lambda z:(-z["gain"],z["new_normal"],z["fp"],-z["tp"]))
    assert opts
    keep=[]
    for budget in (0,2,5,10,20,40,80,160):
        pool=[z for z in opts if z["new_normal"]<=budget]
        if pool:keep.append(pool[0])
    keep+=opts[:4]
    # Disable rescue except mandatory current policy evidence.
    off=dict(cut=1.,history=1,weak=.5)
    q=typed_channel(d,s,h,off)
    keep.append(dict(params=off,tp=int((q&yy).sum()),fp=int((q&~yy).sum()),
        new_normal=int((q&normal).sum()),gain=int((q&yy&~base).sum())))
    unique={json.dumps(z["params"],sort_keys=True):z for z in keep}
    # Independent typed reporting selects high recall under old typed FP budget.
    typed=max(opts,key=lambda z:(z["tp"],-z["fp"],-z["new_normal"]))
    return list(unique.values()),typed,dict(old_tp=int((ref&yy).sum()),old_fp=ref_fp)

def calibrate(root,model,out,reference,reference_calibration,previous_calibration):
    from itertools import product
    d,ms=load_split(root,CAL)
    b,tr=trained(model,ms[0]);s=predict(d,b)
    old,par0,rh=reference_scores(d,ms[0],reference,reference_calibration)
    assert rh==tr["reference_hashes"]
    p27,h27,type_cuts=previous_params(previous_calibration,model,tr)
    y=V2.any_label(d);support=supported(d)
    base=alert(d,old,par0);prior=V27.apply(d,old,par0,s,p27)
    bm=assess(d,base,y,support);pm=assess(d,prior,y,support)
    options={};typed={};details={}
    for h in TYPED:
        options[h],typed[h],details[h]=typed_options(d,s,h,prior,type_cuts[h],y)
    masks={h:[typed_channel(d,s,h,z["params"]) for z in options[h]] for h in TYPED}
    strength=np.maximum.reduce([s[h] for h in CHANNELS]);prot=protected(d)
    vetos=(0.,.3,.5,.6,.7,.8,.9,.95)
    keep={v:prior&~((~prot)&(s["any"]<v)&(strength<v)) for v in vetos}
    active=prior.copy()
    for vals in masks.values():
        for q in vals:active|=q
    ix=np.flatnonzero(active)
    mm={h:[q[ix] for q in masks[h]] for h in TYPED};kk={v:q[ix] for v,q in keep.items()}
    yx=y[ix];fx=d.fault.ne("none").to_numpy()[ix];ax=d.attack.ne("normal").to_numpy()[ix]
    si=np.searchsorted(np.array(CAL),d.seed.to_numpy()[ix])
    def per(mask):return np.bincount(si,weights=mask,minlength=len(CAL)).astype(int)
    bp=base[ix];pp=prior[ix]
    bfp=per(bp&~yx);pfp=per(pp&~yx);bat=per(bp&ax);pat=per(pp&ax);pft=per(pp&fx)
    kinds={h:d.fault.eq(h).to_numpy()[ix] for h in sorted(set(d.fault)-{"none"})}
    pkind={h:int((pp&v).sum()) for h,v in kinds.items()}
    groups=[np.array([condition_for(k)==c for k in CAL]) for c in CONDITIONS]
    candidates=[];checked=0
    for inds in product(*(range(len(mm[h])) for h in TYPED)):
        rescue=np.logical_or.reduce([mm[h][i] for h,i in zip(TYPED,inds)])
        for v in vetos:
            al=kk[v]|rescue;checked+=1
            fp=per(al&~yx);at=per(al&ax);ft=per(al&fx)
            if np.any(at<np.maximum(bat,pat)):continue
            if np.any(fp>bfp+np.maximum(2,bfp//5)):continue
            if any(fp[g].sum()>max(bfp[g].sum(),pfp[g].sum()) or ft[g].sum()<pft[g].sum() for g in groups):continue
            if fp.sum()>min(bfp.sum(),pfp.sum()):continue
            if int(ft.sum())<=int(pft.sum()):continue
            if any(int((al&m).sum())<pkind[h] for h,m in kinds.items()):continue
            par=dict(veto=v,channels={h:options[h][i]["params"] for h,i in zip(TYPED,inds)})
            candidates.append(dict(params=par,tp=int(ft.sum()),fp=int(fp.sum())))
    candidates.sort(key=lambda z:(-z["tp"],z["fp"]))
    strict=[z for z in candidates if z["fp"]<=int(.9*bm["fp"])]
    valid=[]
    for z in candidates[:60]+strict[:60]:
        al=apply(d,old,par0,s,z["params"],p27);met=assess(d,al,y,support)
        if met["unsupported"]>min(bm["unsupported"],pm["unsupported"]) or met["recall"]<pm["recall"]:continue
        if any(sum(met["worlds"][i]["unsupported"] for i in np.flatnonzero(g))>max(sum(bm["worlds"][i]["unsupported"] for i in np.flatnonzero(g)),sum(pm["worlds"][i]["unsupported"] for i in np.flatnonzero(g))) for g in groups):continue
        valid.append(dict(params=z["params"],metrics=met,technical=fault_report(d,al)))
    def quality(z):return (z["technical"]["technical"]["tp"],-z["metrics"]["fp"],-z["metrics"]["unsupported"])
    trial=max(valid,key=quality) if valid else None
    strict=[z for z in valid if z["metrics"]["fp"]<=int(.9*bm["fp"])]
    selected=max(strict,key=quality) if strict else None
    out.mkdir(parents=True,exist_ok=True)
    res=dict(train=list(TRAIN),cal=list(CAL),test=list(TEST),training_hash=V9.sha(model/"training.json"),
        model_hash=tr["model_hash"],columns=b["columns"],source_hashes=tr["source_hashes"],
        v20_calibration_hash=tr["v20_calibration_hash"],reference_hashes=rh,reference_params=par0,
        previous_params=p27,previous_calibration_hash=h27,type_cuts=type_cuts,worlds=ms,
        baseline=bm,previous=pm,baseline_technical=fault_report(d,base),previous_technical=fault_report(d,prior),
        typed=typed,typed_reference=details,options=options,candidates_count=checked,feasible_count=len(candidates),
        trial=trial,selected=selected,edge_window=3)
    (out/"calibration.json").write_text(json.dumps(res,indent=2))
    def compact(z):
        if z is None:return None
        return dict(params=z["params"],metrics={k:z["metrics"][k] for k in ("recall","fpr","fp","unsupported")},technical=z["technical"])
    print("V28_CALIBRATION",json.dumps(dict(baseline={k:bm[k] for k in ("recall","fpr","fp","unsupported")},previous={k:pm[k] for k in ("recall","fpr","fp","unsupported")},baseline_technical=res["baseline_technical"],previous_technical=res["previous_technical"],trial=compact(trial),selected=compact(selected),typed=typed,typed_reference=details,candidates=checked,feasible=len(candidates))),flush=True)

def read_edges(path,m):
    assert V9.sha(path/"edge_observed.pkl")==m["edge_observed_hash"]
    assert V9.sha(path/"edge_truth.pkl")==m["edge_truth_hash"]
    e=pd.read_pickle(path/"edge_observed.pkl")
    truth=pd.read_pickle(path/"edge_truth.pkl")
    pd.testing.assert_frame_equal(e[["seed","u","v","t"]],truth[["seed","u","v","t"]])
    return e,truth

def correlate_for_evaluation(d,e,edge_alarm,node_alarm,typed):
    """Only evaluation maps a scheduled link episode to its simulated
    physical edge. Runtime output is keyed by edge or node, never both
    endpoints attributed as the failed node."""
    obs=e[["seed","u","v","t"]].copy();obs["alarm"]=edge_alarm
    edge=obs.set_index(["seed","u","v","t"]).alarm
    rows=[]
    for (seed,nid,ep,h),g in d[d.fault.ne("none")].groupby(["seed","nid","fault_episode","fault"],sort=False):
        ix=g.index.to_numpy();t=g.t.to_numpy()
        if h=="link_failure":
            topo=Topology(int(seed));u,v=sorted((int(nid),min(topo.adj[int(nid)])))
            hit=edge.reindex(pd.MultiIndex.from_arrays([np.full(len(t),seed),np.full(len(t),u),np.full(len(t),v),t],names=edge.index.names)).to_numpy()
            assert not pd.isna(hit).any();hit=hit.astype(bool)
        elif h in typed:hit=typed[h][ix]
        else:hit=node_alarm[ix]
        generic=node_alarm[ix]
        # Correct-entity evidence: physical edge for link faults, correct
        # typed node channel for new types; node alert for other causes.
        union=generic|hit
        first=np.flatnonzero(union)
        rows.append(dict(seed=int(seed),nid=int(nid),episode=int(ep),kind=h,windows=len(ix),
            node_hits=int(generic.sum()),entity_hits=int(hit.sum()),union_hits=int(union.sum()),
            node_detected=bool(generic.any()),entity_detected=bool(hit.any()),union_detected=bool(union.any()),
            union_delay=int(t[first[0]]-t[0]) if len(first) else None))
    return rows

def decide(d,s,params):
    raw=raw_heads(d);old=d.baseline_decision.to_numpy()
    raw_ex=d.baseline_physical.to_numpy(bool)
    if params is None:return raw,old,raw_ex
    al=alert(d,s,params)
    # Gating refers to emitted class assertions, NOT erasing raw evidence.
    # No special veto on compromise when a technical warning is present.
    p={h:raw[h]&al for h in V8.HEADS}
    p["any"]=al
    a=np.logical_or.reduce([p[h] for h in V3.ATTACKS])
    f=np.logical_or.reduce([p[h] for h in V8.CAUSES])
    z=np.where(a&f,3,np.where(a,2,np.where(f,1,np.where(al,4,0))))
    assert np.array_equal(z!=0,al)
    return p,z,raw_ex&al

def evaluate(path,s,c,model,calibration,out,reference,reference_calibration,previous_calibration):
    d,m=load(path,s,c);b,tr=trained(model,m)
    cp=calibration/"calibration.json";r=json.loads(cp.read_text())
    assert r["training_hash"]==V9.sha(model/"training.json") and r["model_hash"]==tr["model_hash"]
    assert r["source_hashes"]==m["hashes"] and r["v20_calibration_hash"]==m["calibration_hash"]
    assert r["train"]==list(TRAIN) and r["cal"]==list(CAL) and r["test"]==list(TEST)
    t=time.perf_counter();scores=predict(d,b)
    old,par0,rh=reference_scores(d,m,reference,reference_calibration)
    assert rh==r["reference_hashes"]==tr["reference_hashes"] and par0==r["reference_params"]
    p27,h27,tc=previous_params(previous_calibration,model,tr)
    assert p27==r["previous_params"] and h27==r["previous_calibration_hash"] and tc==r["type_cuts"]
    e,truth=read_edges(path,m)
    edge_alarm=edge_hold(e,3)
    assert P.confusion(truth.failed.eq(1).to_numpy(),edge_alarm)==m["edge"]["retention_options"]["3"]
    epred=e.copy();epred["alarm"]=edge_alarm
    pred=d[META+["report_warning","policy_warning","policy_state"]].copy()
    pred["v23a_score"]=old
    for h,v in scores.items():pred["specialist_"+h]=v
    # Separate ungated evidence preserved in output.
    pred["raw_physical"]=d.baseline_physical
    for h in V8.HEADS:pred["raw_"+h]=d["baseline_"+h]
    res={**m,"fusion_calibration_hash":V9.sha(cp),"fusion_model_hash":tr["model_hash"],
        "fusion_seconds":time.perf_counter()-t,"arms":{}}
    out.mkdir(parents=True,exist_ok=True)
    epred.to_csv(out/"edge_predictions.csv.gz",index=False,compression="gzip")
    res["reference_hashes"]=rh
    res["candidate_feasible"]=r["selected"] is not None
    res["trial_feasible"]=r["trial"] is not None
    res["physical_edge"]={"window":r["edge_window"],"baseline":m["edge"]["retention_options"]["0"],"candidate":m["edge"]["retention_options"][str(r["edge_window"])]}
    oldtyped={h:scores[h]>cut for h,cut in r["type_cuts"].items()}
    newtyped={h:typed_channel(d,scores,h,z["params"]) for h,z in r["typed"].items()}
    res["specialists"]={h:P.confusion(target(d,h),newtyped[h]) for h in TYPED}
    res["old_specialists"]={h:P.confusion(target(d,h),oldtyped[h]) for h in TYPED}
    res["entity_metrics"]={}
    for h in TYPED:pred["typed_"+h]=newtyped[h]
    for h in TYPED:pred["old_typed_"+h]=oldtyped[h]
    for name in ARMS:
        if name=="baseline":
            par=None;al=alert(d,old,par0)
        elif name=="v27":
            par=p27;al=V27.apply(d,old,par0,scores,p27)
        else:
            sel=r["trial" if name=="technical_trial" else "selected"]
            par=None if sel is None else sel["params"]
            al=apply(d,old,par0,scores,par,p27) if (sel is not None or name=="technical_trial") else alert(d,old,par0)
        entity_typed=oldtyped if name=="v27" else newtyped if name=="technical_trial" else (newtyped if name=="candidate" and par is not None else {})
        edge_used=edge_alarm if name in ("v27","technical_trial") or (name=="candidate" and par is not None) else e.confirmed.to_numpy(bool)
        erows=correlate_for_evaluation(d,e,edge_used,al,entity_typed)
        pd.DataFrame(erows).to_csv(out/f"{name}_entity_episodes.csv",index=False)
        res["entity_metrics"][name]={}
        for h in sorted({z["kind"] for z in erows}):
            rr=[z for z in erows if z["kind"]==h]
            res["entity_metrics"][name][h]={k:sum(z[k] for z in rr) for k in ("windows","node_hits","entity_hits","union_hits","node_detected","entity_detected","union_detected")}
            res["entity_metrics"][name][h]["episodes"]=len(rr)
        q,z,ex=decide(d,al.astype(float),dict(cut=.5,keep_report=False))
        pred[name+"_decision"]=z;pred[name+"_physical"]=ex
        pred[name+"_attack"]=np.logical_or.reduce([q[h] for h in V3.ATTACKS])
        pred[name+"_fault"]=np.logical_or.reduce([q[h] for h in V8.CAUSES])
        for h in V8.HEADS:pred[name+"_"+h]=q[h]
        mm=V20.metrics(d,q,z,ex)
        item=dict(params=par,metrics=mm,technical=fault_report(d,al),operational={},daily=[])
        # V21's separate report/processor evidence must not reintroduce
        # rejected generic alerts into confirmation. Raw fields retained.
        opframe=pred.copy()
        opframe["report_warning"]=pred.report_warning&pd.Series(z!=0,index=pred.index)
        opframe["policy_warning"]=pred.policy_warning&pd.Series(z!=0,index=pred.index)
        for pol in POLICIES:
            op,events,ep=V21.summarize(opframe,name,pol)
            assert op["raw"]==mm["any_alert"]
            item["operational"][pol]=op
            events.to_csv(out/f"{name}_{pol}_notifications.csv",index=False)
            ep.to_csv(out/f"{name}_{pol}_episodes.csv",index=False)
            item["daily"].append(dict(day=0,policy=pol,observed_days=d.t.nunique()/2880,
                **mm["any_alert"],notifications=len(events),normal_notifications=int(events.normal_at_dispatch.sum()),
                unsupported_notifications=int(events.unsupported_3_windows.sum())))
        res["arms"][name]=item
    pred.to_csv(out/"predictions.csv.gz",index=False,compression="gzip")
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("TEST",s,c,json.dumps({k:v["metrics"]["any_alert"] for k,v in res["arms"].items()}),flush=True)

def bootstrap(rows):
    ids=[[i for i,x in enumerate(rows) if index(x["seed"])%6==j] for j in range(6)]
    assert all(len(q)==2 for q in ids)
    rng=np.random.default_rng(116301)
    ix=np.concatenate([rng.choice(q,size=(10000,len(q)),replace=True) for q in ids],axis=1)
    result={}
    for metric in ("recall","fpr","technical_recall","attack_class_recall","unsupported_per_day"):
        vals={}
        for name in ARMS:
            a=[]
            for x in rows:
                m=x["arms"][name]["metrics"];c=m["any_alert"]
                if metric=="recall":a.append([c["tp"],c["tp"]+c["fn"]])
                elif metric=="fpr":a.append([c["fp"],c["fp"]+c["tn"]])
                elif metric=="technical_recall":
                    q=x["arms"][name]["technical"]["technical"];a.append([q["tp"],q["tp"]+q["fn"]])
                elif metric=="attack_class_recall":a.append([m["attack_episodes"]["detected"],m["attack_episodes"]["episodes"]])
                else:
                    o=x["arms"][name]["operational"]["same_channel"]
                    a.append([o["unsupported_notifications"],o["monitored_world_days"]])
            a=np.asarray(a,float);t=a[ix].sum(axis=1)
            vals[name]=(float(a[:,0].sum()/a[:,1].sum()),t[:,0]/t[:,1])
        result[metric]={n:dict(value=vals[n][0],delta=vals[n][0]-vals["baseline"][0],
            delta_ci95=np.quantile(vals[n][1]-vals["baseline"][1],[.025,.975]).tolist()) for n in ARMS}
    return result

def aggregate(root,out):
    worlds={};paths={}
    for s in TEST:
        for c in CONDITIONS:
            p=root/f"v28-result-{s}-{c}";x=json.loads((p/"summary.json").read_text())
            assert (x["seed"],x["condition"],x["split"])==(s,c,"test")
            worlds[s,c]=x;paths[s,c]=p
        V22.pair_check(worlds[s,"control"],worlds[s,"combined"],paths[s,"control"]/"predictions.csv.gz",paths[s,"combined"]/"predictions.csv.gz")
    for k in ("fusion_model_hash","fusion_calibration_hash","calibration_hash"):
        assert len({x[k] for x in worlds.values()})==1
    out.mkdir(parents=True,exist_ok=True)
    res=dict(train=list(TRAIN),cal=list(CAL),test=list(TEST),total_test_hours=24*len(worlds),groups={})
    table=[];episodes=[];faults=[];typed=[];physical=[];entities=[]
    for c in CONDITIONS:
        rows=[worlds[s,c] for s in TEST]
        g=dict(bootstrap=bootstrap(rows),arms={})
        for name in ARMS:
            z=V22.pool(rows,name);g["arms"][name]=z
            o=z["operational"]["same_channel"]
            table.append(dict(condition=c,arm=name,params=rows[0]["arms"][name]["params"],
                **z["raw"],recall=z["recall"],fpr=z["fpr"],worst_world_fpr=z["worst_world_fpr"],
                attack_class_detected=z["attack_class_episodes"]["detected"],attack_total=z["attack_class_episodes"]["total"],
                raw_normal_per_day=o["raw_normal_per_day"],unsupported_per_day=o["unsupported_notifications_per_day"],
                worlds_over_raw20=o["worlds_over_raw20"],worlds_over_notice2=o["worlds_over_notice2"],
                constraints_violations=len(z["constraints_violations"])))
            for kind,k in o["by_kind"].items():episodes.append(dict(condition=c,arm=name,kind=kind,**k))
            fs=[x["arms"][name]["technical"] for x in rows]
            for h in sorted(set().union(*(x["by_fault"] for x in fs))):
                vals=[x["by_fault"][h] for x in fs if h in x["by_fault"]]
                tp=sum(v["tp"] for v in vals);total=sum(v["total"] for v in vals)
                faults.append(dict(condition=c,arm=name,kind=h,tp=tp,total=total,recall=tp/total))
            for h in ("technical","attack"):
                q=V22.add_conf([x[h] for x in fs]);faults.append(dict(condition=c,arm=name,kind=h,tp=q["tp"],total=q["tp"]+q["fn"],recall=q["tp"]/(q["tp"]+q["fn"])))
        for h in rows[0]["specialists"]:
            for source in ("old_specialists","specialists"):
                q=V22.add_conf([x[source][h] for x in rows]);typed.append(dict(condition=c,arm=source,kind=h,**q))
        for name in ARMS:
            for h in sorted(set().union(*(x["entity_metrics"][name] for x in rows))):
                zs=[x["entity_metrics"][name][h] for x in rows if h in x["entity_metrics"][name]]
                q={k:sum(z[k] for z in zs) for k in zs[0]};entities.append(dict(condition=c,arm=name,kind=h,**q))
            zs=[z for z in entities if z["condition"]==c and z["arm"]==name]
            q={k:sum(z[k] for z in zs) for k in ("windows","node_hits","entity_hits","union_hits","episodes","node_detected","entity_detected","union_detected")}
            entities.append(dict(condition=c,arm=name,kind="all_technical",**q))
        for arm in ("baseline","candidate"):
            q=V22.add_conf([x["physical_edge"][arm] for x in rows]);physical.append(dict(condition=c,arm=arm,window=0 if arm=="baseline" else rows[0]["physical_edge"]["window"],**q,recall=q["tp"]/(q["tp"]+q["fn"]),fpr=q["fp"]/(q["fp"]+q["tn"])))
        res["groups"][c]=g
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    (out/"world_summaries.json").write_text(json.dumps(list(worlds.values()),indent=2))
    pd.DataFrame(table).to_csv(out/"main_table.csv",index=False)
    pd.DataFrame(episodes).to_csv(out/"episode_table.csv",index=False)
    res["candidate_feasible"]=all(x["candidate_feasible"] for x in worlds.values())
    res["reference_hashes"]=next(iter(worlds.values()))["reference_hashes"]
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    pd.DataFrame(faults).to_csv(out/"technical_recall.csv",index=False)
    pd.DataFrame(typed).to_csv(out/"specialist_typed_confusion.csv",index=False)
    res["trial_feasible"]=all(x["trial_feasible"] for x in worlds.values())
    res["technical_recall"]=faults;res["specialist_typed_confusion"]=typed
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    res["physical_edges"]=physical
    pd.DataFrame(physical).to_csv(out/"physical_edges.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    res["entity_metrics"]=entities
    pd.DataFrame(entities).to_csv(out/"entity_metrics.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("V28_TECHNICAL",json.dumps(dict(faults=faults,typed=typed,physical=physical,entities=entities,trial_feasible=res["trial_feasible"],candidate_feasible=res["candidate_feasible"])),flush=True)
    print("V28",json.dumps(dict(table=table,bootstrap={c:g["bootstrap"] for c,g in res["groups"].items()}),indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","prepare","calibrate","evaluate","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=CONDITIONS)
    for k in ("input","model","evidence","previous","calibration","reference","reference-calibration","previous-calibration"):p.add_argument("--"+k,type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="world":world(a.seed,a.condition,a.out)
    elif a.mode=="prepare":prepare(a.input,a.seed,a.condition,a.model,a.evidence,a.previous,a.calibration,a.out)
    elif a.mode=="calibrate":calibrate(a.input,a.model,a.out,a.reference,a.reference_calibration,a.previous_calibration)
    elif a.mode=="evaluate":evaluate(a.input,a.seed,a.condition,a.model,a.calibration,a.out,a.reference,a.reference_calibration,a.previous_calibration)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
