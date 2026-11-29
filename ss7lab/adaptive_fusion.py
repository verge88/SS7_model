"""v0.39: adaptive processor normalization and complementary evidence.
Offline defensive study. No new simulator attack mechanisms or privileged inputs.
Reuse v0.38 TRAIN/CAL; evaluate on new matched TEST seeds.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from . import robust_processor as R
from . import expanded_multiseed as E
from . import empirical_calibration as V
from . import detectors as D
from . import ml_baseline_benchmark as B
from . import hybrid_cascade_benchmark as C

CONDS=R.CONDITIONS+("zero_background",)
TEST=tuple("test_"+c for c in CONDS)
PHASES=R.TRAIN+R.CAL+TEST
NAMES=("Adaptive Hybrid","Corroborated Hybrid","Evidence Recalibrated","Robust Hybrid","Evidence Hybrid")
NEW=NAMES[:3]
OLD=NAMES[3:]

def seed_for(run,phase):
    return R.seed_for(run,phase) if phase in R.TRAIN+R.CAL else 79000+run

def params(run,phase):
    if phase in R.TRAIN+R.CAL:return R.parameters(run,phase)
    c=phase[5:]
    return c,{"weak":.25,"zero":0.,"weak_background":.25,"zero_background":0.}.get(c,1.),c in ("background","weak_background","zero_background")

def world(run,phase,config,out):
    assert phase in TEST
    seed=seed_for(run,phase);c,scale,noise=params(run,phase)
    d,eps,m=V.S.simulate(seed,hours=24,profile=E.PROFILES[(run-1)%3],replay=True,node_processing=True,
        processing_telemetry=True,holding_sampler=V.sampler(config),processor_extra_scale=scale,benign_processor_noise=noise)
    m.update(condition=c,extra_scale=scale,background_noise=noise)
    V.save_world(d,eps,m,out/f"world-{seed}")
    print("WORLD",run,c,seed,len(d),flush=True)

def rolling(x,g,w,kind="mean",minp=None):
    if minp is None:minp=max(3,w//2)
    return x.groupby(g,sort=False).transform(lambda s:getattr(s.rolling(w,min_periods=minp),kind)())

def adaptive(d):
    """Causal local residuals and simultaneous leave-one-out role reference.
    Input counters use log1p encoding. All features use fresh reports only.
    Baseline excludes the current 20-window block; no future data or labels.
    """
    g=D.groups(d)
    fresh=d.kie_received.eq(1)&d.kie_age.eq(0)
    count=np.expm1(d.reported_proc_messages.astype(float)).where(fresh)
    out={}
    for key in ("busy_ms","queue_ms"):
        amount=np.expm1(d["reported_proc_"+key].astype(float)).where(fresh)
        for w in (5,20):
            n=rolling(count,g,w);a=rolling(amount,g,w)
            ratio=np.log1p(a/n.where(n>0))
            old=ratio.groupby(g,sort=False).shift(20)
            med=rolling(old,g,120,"median",30)
            mad=rolling((old-med).abs(),g,120,"median",30)
            q=ratio.groupby([d.t,d.role],sort=False)
            k=q.transform("count")-ratio.notna().astype(int)
            peer=(q.transform("sum")-ratio)/k.where(k>=2)
            stem="adapt_"+key+"_"+str(w)
            out[stem+"_ratio"]=ratio
            out[stem+"_residual"]=(ratio-med).clip(-20,20)
            out[stem+"_robust_z"]=((ratio-med)/(.05+1.4826*mad)).clip(-40,40)
            out[stem+"_role_delta"]=(ratio-peer).clip(-20,20)
    return pd.DataFrame(out,index=d.index).where(fresh,axis=0).astype(np.float32)

def load(root,run,phase):
    s=seed_for(run,phase);d=E.Q.load(root,s);c=B.full_columns(d)
    m=d[E.N.META].copy();m["kie_received"]=d.kie_received.to_numpy();m["kie_age"]=d.kie_age.to_numpy()
    a=adaptive(d);ac=list(a.columns)
    x=B.array(d,c)
    assert int(m.seed.iloc[0])==s
    # Retain no direct absolute CPU telemetry in the new role specialists.
    nc=C.no_proc(c)
    ix=[c.index(k) for k in nc]
    z=np.concatenate((x[:,ix],a.to_numpy()),axis=1)
    z[~np.isfinite(z)]=np.nan
    return m,x,c,z,nc+ac

def prepare(root,run,phase,out):
    d,x,c,z,cols=load(root,run,phase);del x
    s=seed_for(run,phase);ix,y,w=E.sample(d,s,normal=2500)
    # Hard negatives are selected only from benign TRAIN windows.
    # Sample high-tail normalized workload, not simulator settings.
    neg=np.flatnonzero(d.episode.lt(0).to_numpy())
    j=[i for i,k in enumerate(cols) if k.startswith("adapt_") and k.endswith("_ratio")]
    hard=np.max(np.nan_to_num(z[:,j],nan=-1.,posinf=-1.,neginf=-1.),axis=1)
    take=neg[np.argsort(-hard[neg],kind="stable")[:2500]]
    ix=np.union1d(ix,take)
    y=E.labels(d)[ix];q=d.iloc[ix]
    w=np.ones(len(ix));cnt=q.loc[y>0,"episode"].value_counts()
    w[y>0]=1/q.loc[y>0,"episode"].map(cnt).to_numpy()
    for k in range(len(B.LABELS)):
        assert (y==k).any()
        w[y==k]*=len(w)/(len(B.LABELS)*w[y==k].sum())
    np.savez_compressed(out/"sample.npz",x=z[ix],y=y,w=w)
    (out/"schema.json").write_text(json.dumps(dict(cols=cols,seed=s,run=run,phase=phase)))
    print("PREPARE",run,phase,len(ix),len(cols),flush=True)

def fit(root,run,out):
    xs=[];ys=[];ws=[];cols=None
    for phase in R.TRAIN:
        p=root/f"adaptive-train-{run}-{phase}"
        j=json.loads((p/"schema.json").read_text());assert j["seed"]==seed_for(run,phase)
        if cols is None:cols=j["cols"]
        assert cols==j["cols"]
        with np.load(p/"sample.npz",allow_pickle=False) as a:
            xs.append(a["x"]);ys.append(a["y"]);ws.append(a["w"])
    x=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(ws)
    im=SimpleImputer(strategy="median",keep_empty_features=True).fit(x)
    x=im.transform(x).astype(np.float32,copy=False)
    comp=(y==B.LABELS.index("compromise")).astype(int)
    roles={}
    for role in R.R.ROLES:
        i=np.flatnonzero(x[:,cols.index("role_"+role)]==1)
        assert len(np.unique(comp[i]))==2
        roles[role]=E.fit_est(E.hgb(80000+run),x[i],comp[i],w[i])
    joblib.dump(dict(cols=cols,im=im,roles=roles),out/"model.joblib",compress=2)
    print("FIT",run,len(y),len(cols),flush=True)

def score(root,models,reference,run,phase,out):
    d,x,c,z,cols=load(root,run,phase)
    b=joblib.load(reference/"full"/"model.joblib");assert b["cols"]==c
    full,sp=R.predict(d,x,b);del b
    b=joblib.load(reference/"evidence"/"model.joblib");assert b["cols"]==c
    net,ev=R.predict(d,x,b);del b,x
    b=joblib.load(models/"model.joblib");assert b["cols"]==cols
    z=b["im"].transform(z).astype(np.float32,copy=False)
    a=np.zeros(len(d));fresh=(d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy()
    for role in R.R.ROLES:
        i=np.flatnonzero(d.role.eq(role).to_numpy()&fresh)
        if len(i):
            model=b["roles"][role]
            a[i]=np.concatenate([model.predict_proba(z[i[j:j+4096]])[:,1] for j in range(0,len(i),4096)])
    # Preserve the evidence-only main compromise head. A separate adaptive
    # specialist can add evidence; alternative fusion requires agreement.
    p=dict(full,compromise=net["compromise"])
    s={NAMES[0]:dict(p,compromise_behavior=np.maximum(ev,a)),
       NAMES[1]:dict(p,compromise_behavior=np.maximum(ev,np.sqrt(a*net["compromise"]))),
       NAMES[2]:dict(p,compromise_behavior=ev),
       NAMES[3]:dict(full,compromise_behavior=sp),
       NAMES[4]:dict(p,compromise_behavior=ev)}
    assert all(np.isfinite(v).all() for p in s.values() for v in p.values())
    d.to_pickle(out/"meta.pkl")
    np.savez_compressed(out/"scores.npz",**{n+"::"+h:v for n,p in s.items() for h,v in p.items()})
    m=json.loads((root/f"world-{seed_for(run,phase)}"/"transport.json").read_text())
    truth=json.loads((root/f"world-{seed_for(run,phase)}"/"truth.json").read_text())
    (out/"pair.json").write_text(json.dumps(dict(digest=m["background_digest"],truth=truth)))
    if phase in TEST:
        cuts={n:json.loads((reference/str(i)/"cuts.json").read_text())["cuts"] for n,i in zip(OLD,(1,3))}
        (out/"old_cuts.json").write_text(json.dumps(cuts))
    print("SCORE",run,phase,len(d),flush=True)

def read(root,run,phase,name):
    q=root/f"adaptive-score-{run}-{phase}"
    d=pd.read_pickle(q/"meta.pkl");assert int(d.seed.iloc[0])==seed_for(run,phase)
    with np.load(q/"scores.npz",allow_pickle=False) as z:p={k.split("::")[1]:z[k] for k in z.files if k.startswith(name+"::")}
    assert p
    return d,p

def evaluate(root,run,name,out):
    if name in NEW:
        # Use a stricter, prespecified reserve; same operational 20/2 limits.
        E.RAW_CAL=8.;E.NOTICE_CAL=1.0
        cal=[read(root,run,p,name) for p in R.CAL]
        frames=[d for d,p in cal];ps=[p for d,p in cal];del cal
        base=E.calibrate(frames,[{k:v for k,v in p.items() if k!="compromise_behavior"} for p in ps],"HGB + KIE")
        cut=E.calibrate(frames,ps,"Hybrid HGB-KIE",base)
        del frames,ps
    else:
        cut=json.loads((root/f"adaptive-score-{run}-{TEST[0]}"/"old_cuts.json").read_text())[name]
        for phase in TEST:assert cut==json.loads((root/f"adaptive-score-{run}-{phase}"/"old_cuts.json").read_text())[name]
    (out/"cuts.json").write_text(json.dumps(dict(run=run,name=name,cuts=cut,train=[seed_for(run,k) for k in R.TRAIN],cal=[seed_for(run,k) for k in R.CAL],test=seed_for(run,TEST[0]),cal_raw=8 if name in NEW else 12,cal_notice=1 if name in NEW else 1.5),indent=2))
    rows=[];eps=[];ref=None
    for phase in TEST:
        p=root/f"adaptive-score-{run}-{phase}"
        pair=json.loads((p/"pair.json").read_text())
        d,s=read(root,run,phase,name)
        key=d[E.N.META].copy()
        if ref is None:ref=(pair,key)
        else:
            assert ref[0]==pair
            pd.testing.assert_frame_equal(ref[1],key)
        r,e,_=E.measure(d,s,cut,"Hybrid HGB-KIE",run)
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
    a.add_argument("--root",type=Path);a.add_argument("--models",type=Path);a.add_argument("--reference",type=Path);a.add_argument("--config",type=Path)
    a.add_argument("--run",type=int,required=True,choices=E.RUNS);a.add_argument("--phase",choices=PHASES);a.add_argument("--name",choices=NAMES)
    a.add_argument("--output",type=Path,required=True)
    q=a.parse_args();q.output.mkdir(parents=True,exist_ok=True)
    if q.command=="world":world(q.run,q.phase,q.config,q.output)
    elif q.command=="prepare":prepare(q.root,q.run,q.phase,q.output)
    elif q.command=="fit":fit(q.root,q.run,q.output)
    elif q.command=="score":score(q.root,q.models,q.reference,q.run,q.phase,q.output)
    else:evaluate(q.root,q.run,q.name,q.output)
if __name__=="__main__":main()
