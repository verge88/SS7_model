"""v0.42 paired defensive observation study.
Existing noisy passive link monitor, extra neighbor summaries from KIE.
No attack changes, no ground-truth labels in inputs.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve,roc_auc_score,average_precision_score
from . import expanded_multiseed as E
from . import adaptive_fusion as A
from . import robust_processor as R
from . import graph_sequence as G
from . import empirical_calibration as V
from . import ml_baseline_benchmark as B
from . import hybrid_cascade_benchmark as C
from . import detectors as D
from .network import OPS,stage_count
from . import monitor as M
from . import kie_transaction_pilot as K

RUNS=tuple(range(1,6))
TRAIN=tuple("train_"+str(i) for i in range(1,5))
CAL=tuple("cal_"+str(i) for i in range(1,5))
CONDS=("nominal","zero","weak_background")
TEST=tuple("test_"+c for c in CONDS)
PHASES=TRAIN+CAL+TEST
GROUPS=("base","edge","independent")
NAMES=("Matched KIE","Adjacent KIE","Independent Observation","Corroborated Recalibrated")
NEW=NAMES

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 87000+100*(TRAIN+CAL).index(phase)+run if phase in TRAIN+CAL else 89000+run

def params(run,phase):
    if phase in TRAIN+CAL:
        i=(TRAIN+CAL).index(phase)%4
        c=("nominal","weak","zero","background")[(i+run-1)%4]
    else:c=phase[5:]
    return c,{"weak":.25,"zero":0.,"weak_background":.25}.get(c,1.),c in ("background","weak_background")

def observe_independent(h,epoch):
    # The existing passive monitor observes successfully delivered abstract
    # hops independently of the reporting agent, with its documented error.
    # Assumption: trusted sensor channel provides synchronized counts to
    # coordinator; its transfer latency/overhead is not simulated.
    rows=M.observe(h,epoch)
    for row in rows:
        n=row["nid"]
        observed=M.measured(h.e.tap[epoch,n],np.random.default_rng(
            np.random.SeedSequence([h.seed,700,epoch,n])),miss=.012,extra=.005)
        f=M.features(observed)
        for k,v in f.items():
            if k in ("log_in","log_out","imbalance") or k.startswith(("in_","out_","share_")):
                row["sensor_"+k]=v
    return rows

def world(run,phase,config,out):
    seed=seed_for(run,phase);c,scale,noise=params(run,phase)
    slot=(TRAIN+CAL).index(phase) if phase in TRAIN+CAL else 8
    profile=E.PROFILES[(run-1+slot)%3]
    old=V.S.observe
    try:
        V.S.observe=observe_independent
        d,eps,m=V.S.simulate(seed,hours=24,profile=profile,replay=True,node_processing=True,
            processing_telemetry=True,holding_sampler=V.sampler(config),processor_extra_scale=scale,
            benign_processor_noise=noise,stage=True,edge_context=True)
    finally:V.S.observe=old
    m.update(condition=c,extra_scale=scale,background_noise=noise,independent_observation=True)
    V.save_world(d,eps,m,out/f"world-{seed}")
    print("WORLD",run,phase,seed,len(d),flush=True)

def extra_features(d,prefixes):
    g=D.groups(d);fresh=d.kie_received.eq(1)&d.kie_age.eq(0)
    names=[k for k in d if k.startswith(prefixes) and not k.endswith(("_z10","_z60"))]
    assert names
    f={}
    for k in names:
        x=d[k].astype(float).where(fresh)
        if k.startswith("edge_"):
            # Existing edge_context includes coverage and summaries of
            # authenticated same-window adjacent reports.
            f["extra_"+k]=x
        else:
            prev=x.groupby(g,sort=False).shift(1)
            mu=prev.groupby(g,sort=False).transform(lambda s:s.rolling(60,min_periods=20).mean())
            f["extra_"+k]=x
            f["extra_"+k+"_delta"]=(x-mu).clip(-40,40)
    return pd.DataFrame(f,index=d.index).where(fresh,axis=0).astype(np.float32)

def load(root,run,phase):
    seed=seed_for(run,phase);d=E.Q.load(root,seed)
    c=[k for k in B.full_columns(d) if not k.startswith(("stage_","txn_","edge_","sensor_","tap_"))]
    m=d[E.N.META].copy();m["kie_received"]=d.kie_received.to_numpy();m["kie_age"]=d.kie_age.to_numpy()
    assert int(m.seed.iloc[0])==seed
    x=B.array(d,c)
    nc=C.no_proc(c);ix=[c.index(k) for k in nc];net=x[:,ix]
    a=A.adaptive(d);ac=list(a.columns)
    adaptive=np.concatenate((net,a.to_numpy()),axis=1)
    t=K.stage_features(d)
    ed=extra_features(d,("edge_peer_",))
    sens=extra_features(d,("sensor_","tap_"))
    ext=np.concatenate((net,t.to_numpy(),ed.to_numpy(),sens.to_numpy()),axis=1)
    cols=nc+list(t.columns)+list(ed.columns)+list(sens.columns)
    assert not any("proc_" in k or k.startswith(("processor_","local_","norm_local_")) for k in cols)
    assert not any("tap_" in k or "sensor_" in k for k in nc+list(t.columns)+list(ed.columns))
    assert len(set(cols))==len(cols)
    ext[~np.isfinite(ext)]=np.nan;adaptive[~np.isfinite(adaptive)]=np.nan
    return m,x,c,adaptive,nc+ac,ext,cols,[len(nc)+len(t.columns),len(nc)+len(t.columns)+len(ed.columns)]

def choose_columns(cols,split,group):
    stop=split[0] if group=="base" else split[1] if group=="edge" else len(cols)
    assert group in GROUPS
    return list(range(stop))

def prepare(root,run,phase,out):
    d,x,c,a,ac,z,cols,split=load(root,run,phase);del x,a
    s=seed_for(run,phase);ix,y,w=E.sample(d,s,normal=2500)
    np.savez_compressed(out/"sample.npz",x=z[ix],y=y,w=w)
    (out/"schema.json").write_text(json.dumps(dict(cols=cols,split=split,seed=s,run=run,phase=phase)))
    print("PREPARE",run,phase,len(ix),len(cols),split,flush=True)

def fit(root,run,group,out):
    xs=[];ys=[];ws=[];cols=None;ix=None
    for phase in TRAIN:
        p=root/f"kie42-train-{run}-{phase}"
        j=json.loads((p/"schema.json").read_text());assert j["seed"]==seed_for(run,phase)
        if cols is None:cols=j["cols"];ix=choose_columns(cols,j["split"],group)
        assert cols==j["cols"] and ix==choose_columns(cols,j["split"],group)
        with np.load(p/"sample.npz",allow_pickle=False) as a:
            xs.append(a["x"][:,ix]);ys.append(a["y"]);ws.append(a["w"])
    x=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(ws);del xs,ys,ws
    names=[cols[i] for i in ix]
    im=SimpleImputer(strategy="median",keep_empty_features=True).fit(x)
    x=im.transform(x).astype(np.float32,copy=False)
    comp=(y==B.LABELS.index("compromise")).astype(int)
    roles={}
    for role in R.R.ROLES:
        i=np.flatnonzero(x[:,names.index("role_"+role)]==1)
        assert len(np.unique(comp[i]))==2
        roles[role]=E.fit_est(E.hgb(90000+run),x[i],comp[i],w[i])
    joblib.dump(dict(cols=names,im=im,roles=roles,ix=ix),out/"model.joblib",compress=2)
    (out/"features.json").write_text(json.dumps(dict(group=group,cols=names,rows=len(y)),indent=2))
    print("FIT",run,group,len(y),len(names),flush=True)

def base_scores(d,x,c,a,ac,reference):
    b=joblib.load(reference/"full"/"model.joblib");assert b["cols"]==c
    full,_=R.predict(d,x,b);del b
    b=joblib.load(reference/"evidence"/"model.joblib");assert b["cols"]==c
    net,ev=R.predict(d,x,b);del b
    v=G.specialist(d,a,joblib.load(reference/"adaptive"/"model.joblib"),ac)
    return dict(full,compromise=net["compromise"],compromise_behavior=np.maximum(ev,np.sqrt(v*net["compromise"])))

def diag(d,s,run,phase,name):
    """Retrospective separability only. No ROC-derived cut enters a detector."""
    rows=[];normal=d.episode.lt(0)
    for mode in ("truthful","partial","adaptive"):
        pos=d.attack.eq("compromise")&d["mode"].eq(mode)
        for role in ("all",)+tuple(R.R.ROLES):
            keep=(normal|pos)&(d.role.eq(role) if role!="all" else True)
            y=pos[keep].to_numpy();v=s[keep.to_numpy()]
            assert y.any() and (~y).any()
            fpr,tpr,_=roc_curve(y,v)
            rows.append(dict(run=run,condition=params(run,phase)[0],group=name,mode=mode,role=role,
                positives=int(y.sum()),negatives=int((~y).sum()),auc=roc_auc_score(y,v),
                ap=average_precision_score(y,v),tpr_at_fpr_001=float(tpr[fpr<=.001].max())))
    return rows

def transport(root,run,phase):
    q=root/f"world-{seed_for(run,phase)}"
    m=json.loads((q/"transport.json").read_text())
    truth=json.loads((q/"truth.json").read_text())
    return m,truth

def score(root,models,reference,run,phase,out):
    d,x,c,a,ac,z,cols,split=load(root,run,phase)
    p=base_scores(d,x,c,a,ac,reference);del x,a
    s={};diagnostic=[]
    for group,name in zip(GROUPS,NAMES):
        b=joblib.load(models/f"kie42-fit-{run}-{group}"/"model.joblib")
        ix=b["ix"];v=G.specialist(d,z[:,ix],b,[cols[i] for i in ix]);del b
        if phase in TEST:diagnostic+=diag(d,v,run,phase,group)
        s[name]=dict(p,compromise_behavior=np.maximum(p["compromise_behavior"],v))
    del z
    s[NAMES[3]]=p
    d.to_pickle(out/"meta.pkl")
    np.savez_compressed(out/"scores.npz",**{n+"::"+h:v for n,q in s.items() for h,v in q.items()})
    m,truth=transport(root,run,phase)
    assert m["stage_enabled"] and m["independent_observation"]
    (out/"pair.json").write_text(json.dumps(dict(digest=m["background_digest"],truth=truth)))
    if phase in TEST:
        pd.DataFrame(diagnostic).to_csv(out/"diagnostic.csv",index=False)
    print("SCORE",run,phase,len(d),flush=True)

def read(root,run,phase,name):
    q=root/f"kie42-score-{run}-{phase}"
    d=pd.read_pickle(q/"meta.pkl")
    with np.load(q/"scores.npz",allow_pickle=False) as z:p={k.split("::")[1]:z[k] for k in z.files if k.startswith(name+"::")}
    assert p and int(d.seed.iloc[0])==seed_for(run,phase)
    return d,p

def evaluate(root,run,name,out):
    E.RAW_CAL=8.;E.NOTICE_CAL=1.
    if name in NEW:
        cal=[read(root,run,p,name) for p in CAL]
        frames=[d for d,p in cal];ps=[p for d,p in cal];del cal
        base=E.calibrate(frames,[{k:v for k,v in p.items() if k!="compromise_behavior"} for p in ps],"HGB + KIE")
        cut=E.calibrate(frames,ps,"Hybrid HGB-KIE",base)
        del frames,ps
    else:
        cut=json.loads((root/f"kie42-score-{run}-{TEST[0]}"/"original_cuts.json").read_text())
        for phase in TEST:assert cut==json.loads((root/f"kie42-score-{run}-{phase}"/"original_cuts.json").read_text())
    (out/"cuts.json").write_text(json.dumps(dict(run=run,name=name,cuts=cut,train=[seed_for(run,k) for k in TRAIN] if name in NEW else None,
        cal=[seed_for(run,k) for k in CAL] if name in NEW else None,test=seed_for(run,TEST[0]),cal_raw=8,cal_notice=1),indent=2))
    rows=[];eps=[];ref=None
    for phase in TEST:
        q=root/f"kie42-score-{run}-{phase}"
        pair=json.loads((q/"pair.json").read_text())
        d,p=read(root,run,phase,name)
        key=d[E.N.META].copy()
        if ref is None:ref=(pair,key)
        else:
            assert ref[0]==pair
            pd.testing.assert_frame_equal(ref[1],key)
        r,e,_=E.measure(d,p,cut,"Hybrid HGB-KIE",run)
        c,scale,noise=params(run,phase)
        r.update(name=name,condition=c,phase=phase,extra_scale=scale,background_noise=noise)
        r["compromise_typed"]=100*float(e.loc[e.attack.eq("compromise"),"typed"].mean())
        for mode in ("truthful","partial","adaptive"):
            r["typed_"+mode]=100*float(e.loc[e.attack.eq("compromise")&e["mode"].eq(mode),"typed"].mean())
        e["model"]=name;e["condition"]=c;e["phase"]=phase
        rows.append(r);eps.append(e)
        print("TEST",run,name,c,r["episode_recall"],r["typed_truthful"],r["raw_day"],r["budget_ok"],flush=True)
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False);pd.concat(eps,ignore_index=True).to_csv(out/"episodes.csv",index=False)

def main():
    a=argparse.ArgumentParser()
    a.add_argument("command",choices=("world","prepare","fit","score","evaluate"))
    a.add_argument("--root",type=Path);a.add_argument("--base-root",type=Path);a.add_argument("--models",type=Path);a.add_argument("--reference",type=Path);a.add_argument("--config",type=Path)
    a.add_argument("--run",type=int,required=True,choices=RUNS);a.add_argument("--phase",choices=PHASES);a.add_argument("--group",choices=GROUPS);a.add_argument("--name",choices=NAMES)
    a.add_argument("--output",type=Path,required=True)
    q=a.parse_args();q.output.mkdir(parents=True,exist_ok=True)
    if q.command=="world":world(q.run,q.phase,q.config,q.output)
    elif q.command=="prepare":prepare(q.root,q.run,q.phase,q.output)
    elif q.command=="fit":fit(q.root,q.run,q.group,q.output)
    elif q.command=="score":score(q.root,q.models,q.reference,q.run,q.phase,q.output)
    else:evaluate(q.root,q.run,q.name,q.output)
if __name__=="__main__":main()
