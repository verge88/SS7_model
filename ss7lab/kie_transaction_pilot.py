"""v0.41: pilot evaluation of additional observable KIE transaction counters.
Offline defensive study: use existing symbolic simulator observations only.
No new attack mechanisms, labels as features, or privileged tap observations.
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

RUNS=tuple(range(1,6))
TRAIN=tuple("train_"+str(i) for i in range(1,5))
CAL=tuple("cal_"+str(i) for i in range(1,5))
CONDS=("nominal","zero","weak_background")
TEST=tuple("test_"+c for c in CONDS)
BASE=tuple("base_"+c for c in CONDS)
PHASES=TRAIN+CAL+TEST+BASE
GROUPS=("network","extended","stage")
NAMES=("Matched Network Hybrid","Extended KIE Hybrid","Corroborated Recalibrated","Original KIE")
NEW=NAMES[:3]

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 83000+100*(TRAIN+CAL).index(phase)+run if phase in TRAIN+CAL else 85000+run

def params(run,phase):
    if phase in TRAIN+CAL:
        i=(TRAIN+CAL).index(phase)%4
        c=("nominal","weak","zero","background")[(i+run-1)%4]
    else:c=phase[5:]
    return c,{"weak":.25,"zero":0.,"weak_background":.25}.get(c,1.),c in ("background","weak_background")

def world(run,phase,config,out):
    seed=seed_for(run,phase);c,scale,noise=params(run,phase)
    stage=phase not in BASE
    slot=(TRAIN+CAL).index(phase) if phase in TRAIN+CAL else 8
    profile=E.PROFILES[(run-1+slot)%3]
    d,eps,m=V.S.simulate(seed,hours=24,profile=profile,replay=True,node_processing=True,
        processing_telemetry=True,holding_sampler=V.sampler(config),processor_extra_scale=scale,
        benign_processor_noise=noise,stage=stage)
    m.update(condition=c,extra_scale=scale,background_noise=noise)
    V.save_world(d,eps,m,out/f"world-{seed}")
    print("WORLD",run,phase,seed,stage,len(d),flush=True)

def stage_features(d):
    """Generic per-service distributions and causal temporal departures.
    These are abstract stage counter summaries, not real protocol decoding.
    Only fresh authenticated report observations; never local/tap/label data.
    """
    g=D.groups(d);fresh=d.kie_received.eq(1)&d.kie_age.eq(0)
    out={}
    for direction in ("in","out"):
        for op in OPS:
            keys=["stage_reported_"+direction+"_"+op+"_"+str(j) for j in range(stage_count(op))]
            x=d[keys].astype(float).where(fresh,axis=0)
            n=np.expm1(x).clip(lower=0)
            block=n.groupby(g,sort=False).transform(lambda s:s.rolling(10,min_periods=5).sum())
            total=block.sum(axis=1,min_count=len(keys))
            shares=(block+.5).div(total+.5*len(keys),axis=0)
            for k in keys:
                past=shares[k].groupby(g,sort=False).shift(10)
                ref=past.groupby(g,sort=False).transform(lambda s:s.rolling(120,min_periods=30).mean())
                out["txn_"+k+"_count"]=x[k]
                out["txn_"+k+"_share"]=shares[k]
                out["txn_"+k+"_delta"]=(shares[k]-ref).clip(-1,1)
    return pd.DataFrame(out,index=d.index).where(fresh,axis=0).astype(np.float32)

def load(root,run,phase):
    seed=seed_for(run,phase);d=E.Q.load(root,seed)
    c=[k for k in B.full_columns(d) if not k.startswith(("stage_","txn_"))]
    m=d[E.N.META].copy();m["kie_received"]=d.kie_received.to_numpy();m["kie_age"]=d.kie_age.to_numpy()
    assert int(m.seed.iloc[0])==seed
    x=B.array(d,c)
    nc=C.no_proc(c);ix=[c.index(k) for k in nc]
    net=x[:,ix]
    a=A.adaptive(d);ac=list(a.columns)
    adaptive=np.concatenate((net,a.to_numpy()),axis=1)
    adaptive[~np.isfinite(adaptive)]=np.nan
    if phase in BASE:return m,x,c,adaptive,nc+ac,None,None,None
    t=stage_features(d);tc=list(t.columns)
    ext=np.concatenate((net,t.to_numpy()),axis=1)
    ext[~np.isfinite(ext)]=np.nan
    assert not any("proc_" in k or k.startswith(("processor_","tap_","local_","norm_local_")) for k in nc+tc)
    return m,x,c,adaptive,nc+ac,ext,nc+tc,len(nc)

def choose_columns(cols,split,group):
    if group=="network":return list(range(split))
    if group=="extended":return list(range(len(cols)))
    assert group=="stage"
    return [i for i,k in enumerate(cols[:split]) if k.startswith("role_")]+list(range(split,len(cols)))

def prepare(root,run,phase,out):
    d,x,c,a,ac,z,cols,split=load(root,run,phase);del x,a
    s=seed_for(run,phase);ix,y,w=E.sample(d,s,normal=2500)
    np.savez_compressed(out/"sample.npz",x=z[ix],y=y,w=w)
    (out/"schema.json").write_text(json.dumps(dict(cols=cols,split=split,seed=s,run=run,phase=phase)))
    print("PREPARE",run,phase,len(ix),len(cols),split,flush=True)

def fit(root,run,group,out):
    xs=[];ys=[];ws=[];cols=None;ix=None
    for phase in TRAIN:
        p=root/f"kie41-train-{run}-{phase}"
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
        roles[role]=E.fit_est(E.hgb(86000+run),x[i],comp[i],w[i])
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

def score(root,models,reference,run,phase,out,base_root=None):
    d,x,c,a,ac,z,cols,split=load(root,run,phase)
    p=base_scores(d,x,c,a,ac,reference);del x,a
    s={};diagnostic=[]
    for group in GROUPS:
        b=joblib.load(models/f"kie41-fit-{run}-{group}"/"model.joblib")
        ix=b["ix"];v=G.specialist(d,z[:,ix],b,[cols[i] for i in ix]);del b
        if phase in TEST:diagnostic+=diag(d,v,run,phase,group)
        if group!="stage":
            n=NAMES[0] if group=="network" else NAMES[1]
            s[n]=dict(p,compromise_behavior=np.maximum(p["compromise_behavior"],v))
    del z
    s[NAMES[2]]=p
    d.to_pickle(out/"meta.pkl")
    np.savez_compressed(out/"scores.npz",**{n+"::"+h:v for n,q in s.items() for h,v in q.items()})
    m,truth=transport(root,run,phase)
    assert m["stage_enabled"]
    (out/"pair.json").write_text(json.dumps(dict(digest=m["background_digest"],truth=truth)))
    if phase in TEST:
        assert base_root is not None
        k="base_"+phase[5:]
        db,xb,cb,ab,abc,_,_,_=load(base_root,run,k)
        pd.testing.assert_frame_equal(d[E.N.META],db[E.N.META])
        mb,tb=transport(base_root,run,k)
        assert not mb["stage_enabled"]
        assert truth==tb and m["background_digest"]==mb["background_digest"]
        pb=base_scores(db,xb,cb,ab,abc,reference)
        db.to_pickle(out/"base_meta.pkl")
        np.savez_compressed(out/"base_scores.npz",**pb)
        cut=json.loads((reference/"cuts.json").read_text())["cuts"]
        (out/"original_cuts.json").write_text(json.dumps(cut))
        pd.DataFrame(diagnostic).to_csv(out/"diagnostic.csv",index=False)
        tr=[]
        for arch,t,obs in (("expanded",m,d),("original",mb,db)):
            tr.append(dict(run=run,condition=params(run,phase)[0],architecture=arch,
                seed=t["seed"],wire_mb=t["kie_wire_bytes"]/1e6,management_mb=t["management_bytes"]/1e6,
                max_kie_util_pct=100*t["max_kie_util"],delivery_pct=100*t["received"]/t["polls"],
                mean_rtt_ms=np.nan))
        # RTT is not in the compact metadata; use direct raw observations.
        for r,rt in zip(tr,(root,base_root)):
            raw=pd.read_pickle(rt/f"world-{seed_for(run,phase)}"/"observed.pkl")
            r["mean_rtt_ms"]=1000*raw.kie_rtt.mean()
        pd.DataFrame(tr).to_csv(out/"transport.csv",index=False)
    print("SCORE",run,phase,len(d),flush=True)

def read(root,run,phase,name):
    q=root/f"kie41-score-{run}-{phase}"
    if name==NAMES[3]:
        d=pd.read_pickle(q/"base_meta.pkl")
        with np.load(q/"base_scores.npz",allow_pickle=False) as z:p={h:z[h] for h in z.files}
    else:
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
        cut=json.loads((root/f"kie41-score-{run}-{TEST[0]}"/"original_cuts.json").read_text())
        for phase in TEST:assert cut==json.loads((root/f"kie41-score-{run}-{phase}"/"original_cuts.json").read_text())
    (out/"cuts.json").write_text(json.dumps(dict(run=run,name=name,cuts=cut,train=[seed_for(run,k) for k in TRAIN] if name in NEW else None,
        cal=[seed_for(run,k) for k in CAL] if name in NEW else None,test=seed_for(run,TEST[0]),cal_raw=8,cal_notice=1),indent=2))
    rows=[];eps=[];ref=None
    for phase in TEST:
        q=root/f"kie41-score-{run}-{phase}"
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
    elif q.command=="score":score(q.root,q.models,q.reference,q.run,q.phase,q.output,q.base_root)
    else:evaluate(q.root,q.run,q.name,q.output)
if __name__=="__main__":main()
