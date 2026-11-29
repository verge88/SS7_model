"""v0.38: robust defensive detector under synthetic processor variation.
No new attack mechanisms, no additional privileged data, and no use of
scenario metadata as model inputs. Holding-time fit is frozen from v0.37.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from . import expanded_multiseed as E
from . import empirical_calibration as V
from . import simulator as S
from . import ml_baseline_benchmark as B
from . import hybrid_cascade_benchmark as C
from . import rolecut_development as R
from . import detectors as D

TRAIN=E.TRAIN_PHASES
CAL=E.CAL_PHASES
CONDITIONS=("nominal","weak","zero","background","weak_background")
TEST=tuple("test_"+c for c in CONDITIONS)
PHASES=TRAIN+CAL+TEST
NAMES=("Robust HGB","Robust Hybrid","Robust HGB No CPU","Evidence Hybrid")
FROZEN=("Nominal HGB","Nominal Hybrid")
ALL=NAMES+FROZEN
HYBRIDS=(NAMES[1],NAMES[3],FROZEN[1])
GROUPS=("full","evidence")

def seed_for(run,phase):
    assert run in E.RUNS and phase in PHASES
    slot=PHASES.index(phase) if phase not in TEST else 16
    return 74000+100*slot+run

def profile_for(run,phase):
    slot=PHASES.index(phase) if phase not in TEST else 16
    return E.PROFILES[(run-1+slot)%3]

def parameters(run,phase):
    s=seed_for(run,phase)
    if phase in TRAIN:
        i=TRAIN.index(phase);condition=CONDITIONS[(i+run-1)%4]
        rng=np.random.default_rng(s+380000)
        scale=float(rng.uniform(.7,1.3)) if condition in ("nominal","background") else float(rng.uniform(.1,.5)) if condition=="weak" else 0.
    elif phase in CAL:
        condition=CONDITIONS[(CAL.index(phase)+run-1)%4]
        scale={"weak":.25,"zero":0.}.get(condition,1.)
    else:
        condition=phase[len("test_"):]
        scale={"weak":.25,"zero":0.,"weak_background":.25}.get(condition,1.)
    return condition,scale,condition in ("background","weak_background")

def world(run,phase,config,out):
    seed=seed_for(run,phase);condition,scale,noise=parameters(run,phase)
    d,eps,m=S.simulate(seed,hours=24,profile=profile_for(run,phase),replay=True,node_processing=True,
        processing_telemetry=True,holding_sampler=V.sampler(config),
        processor_extra_scale=scale,benign_processor_noise=noise)
    m["condition"]=condition;m["extra_scale"]=scale;m["background_noise"]=noise
    V.save_world(d,eps,m,out/f"world-{seed}")
    print("WORLD",run,phase,seed,condition,scale,len(d),flush=True)

def load(root,run,phase):
    # Reuse the production feature code and its assertions. No knowledge of
    # condition, scale or other simulator truth enters the classifier.
    s=seed_for(run,phase)
    d=E.Q.load(root,s);c=B.full_columns(d)
    m=d[E.N.META].copy();m["kie_received"]=d.kie_received.to_numpy();m["kie_age"]=d.kie_age.to_numpy()
    assert m.seed.nunique()==1 and int(m.seed.iloc[0])==s
    assert not set(c)&{"condition","extra_scale","background_noise","seed","t","nid","episode","attack","mode","severity"}
    return m,B.array(d,c),c

def indices(cols,group):
    if group=="full":main=list(cols);special=C.specialist(cols)
    else:
        main=C.no_proc(cols)
        # Non-CPU own-node and independently reported peer/zone observations.
        # The specialist is allowed the same information as the evidence main,
        # conditioned only on static role and fresh-report availability.
        special=[k for k in main if k.startswith(("reported_","norm_reported_","peer_","zone_","kie_","role_"))]
        assert special and any(k.startswith("peer_") for k in special)
        assert not any("proc_" in k or k.startswith("processor_") for k in main+special)
    assert main and special
    return [cols.index(k) for k in main],[cols.index(k) for k in special]

def fit(root,run,group,out):
    xs=[];ys=[];ws=[];cols=None;ix_main=None;ix_special=None
    for phase in TRAIN:
        d,x,c=load(root,run,phase)
        if cols is None:
            cols=c;ix_main,ix_special=indices(c,group)
        assert c==cols
        i,y,w=E.sample(d,seed_for(run,phase),normal=2500)
        xs.append(x[i][:,ix_main]);ys.append(y);ws.append(w)
        del d,x
    x=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(ws);del xs,ys,ws
    im=SimpleImputer(strategy="median",keep_empty_features=True).fit(x)
    x=im.transform(x).astype(np.float32,copy=False)
    names=[cols[k] for k in ix_main];si=[names.index(cols[k]) for k in ix_special]
    seed=78000+run;comp=(y==B.LABELS.index("compromise")).astype(int)
    main=E.fit_est(E.hgb(seed),x,y,w)
    roles={}
    for role in R.ROLES:
        i=np.flatnonzero(x[:,names.index("role_"+role)]==1)
        assert len(np.unique(comp[i]))==2
        roles[role]=E.fit_est(E.hgb(seed+1),x[i][:,si],comp[i],w[i])
    joblib.dump(dict(cols=cols,im=im,main=main,roles=roles,main_ix=ix_main,si=si),out/"model.joblib",compress=2)
    (out/"features.json").write_text(json.dumps(dict(group=group,main=names,specialist=[names[i] for i in si],rows=len(y)),indent=2))
    print("FIT",run,group,len(y),len(names),len(si),flush=True)

def predict(d,x,b):
    a=b["im"].transform(x[:,b["main_ix"]]).astype(np.float32,copy=False)
    def prob(m,v):return np.concatenate([m.predict_proba(v[i:i+4096]) for i in range(0,len(v),4096)])
    v=prob(b["main"],a)
    p={h:v[:,i].astype(float) for i,h in enumerate(B.LABELS) if i}
    sp=np.zeros(len(d));fresh=(d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy()
    for role in R.ROLES:
        i=np.flatnonzero(d.role.eq(role).to_numpy()&fresh)
        if len(i):sp[i]=prob(b["roles"][role],a[i][:,b["si"]])[:,1]
    return p,sp

def score(root,models,run,phase,out,reference=None):
    d,x,c=load(root,run,phase)
    b=joblib.load(models/f"robust-fit-{run}-full"/"model.joblib")
    assert b["cols"]==c
    full,sp=predict(d,x,b);del b
    b=joblib.load(models/f"robust-fit-{run}-evidence"/"model.joblib")
    assert b["cols"]==c
    net,ev=predict(d,x,b);del b
    scores={NAMES[0]:full,NAMES[1]:dict(full,compromise_behavior=sp),NAMES[2]:net,
        NAMES[3]:dict(full,compromise=net["compromise"],compromise_behavior=ev)}
    if phase in TEST:
        old=joblib.load(reference/"models.joblib");assert old["cols"]==c
        fb=dict(cols=c,im=old["im"],main=old["est"]["HGB + KIE"],roles={r:old["est"]["role_"+r] for r in R.ROLES},main_ix=list(range(len(c))),si=old["ki"])
        q,z=predict(d,x,fb);del old,fb
        scores[FROZEN[0]]=q;scores[FROZEN[1]]=dict(q,compromise_behavior=z)
        cuts=json.loads((reference/"selection.json").read_text())["cuts"]
        (out/"frozen_cuts.json").write_text(json.dumps({FROZEN[0]:cuts["HGB + KIE"],FROZEN[1]:cuts["Hybrid HGB-KIE"]},indent=2))
    del x
    assert all(np.isfinite(v).all() for p in scores.values() for v in p.values())
    d.to_pickle(out/"meta.pkl")
    np.savez_compressed(out/"scores.npz",**{n+"::"+h:v for n,p in scores.items() for h,v in p.items()})
    m=json.loads((root/f"world-{seed_for(run,phase)}"/"transport.json").read_text())
    truth=json.loads((root/f"world-{seed_for(run,phase)}"/"truth.json").read_text())
    (out/"pair.json").write_text(json.dumps(dict(seed=m["seed"],condition=m["condition"],extra_scale=m["extra_scale"],background_noise=m["background_noise"],background_digest=m["background_digest"],truth=truth)))
    print("SCORED",run,phase,len(d),flush=True)

def read(root,run,phase,name):
    q=root/f"robust-score-{run}-{phase}"
    d=pd.read_pickle(q/"meta.pkl");assert int(d.seed.iloc[0])==seed_for(run,phase)
    with np.load(q/"scores.npz",allow_pickle=False) as z:p={k.split("::")[1]:z[k] for k in z.files if k.startswith(name+"::")}
    assert p
    return d,p

def evaluate(root,run,name,out):
    # A single common threshold vector per detector across all CAL regimes.
    frames=[];ps=[]
    if name in FROZEN:
        cut=json.loads((root/f"robust-score-{run}-{TEST[0]}"/"frozen_cuts.json").read_text())[name]
        for phase in TEST:
            assert cut==json.loads((root/f"robust-score-{run}-{phase}"/"frozen_cuts.json").read_text())[name]
    else:
        pairs=[read(root,run,p,name) for p in CAL]
        frames=[d for d,p in pairs];ps=[p for d,p in pairs];del pairs
        if name in HYBRIDS:
            main=[{k:v for k,v in p.items() if k!="compromise_behavior"} for p in ps]
            anchor=E.calibrate(frames,main,"HGB + KIE")
            cut=E.calibrate(frames,ps,"Hybrid HGB-KIE",anchor)
        else:cut=E.calibrate(frames,ps,"HGB + KIE")
    hybrid=name in HYBRIDS;measure_name="Hybrid HGB-KIE" if hybrid else "HGB + KIE"
    def result(d,p,phase):
        r,e,_=E.measure(d,p,cut,measure_name,run)
        condition,scale,noise=parameters(run,phase)
        r.update(name=name,phase=phase,condition=condition,extra_scale=scale,background_noise=noise)
        r["compromise_typed"]=100*float(e.loc[e.attack.eq("compromise"),"typed"].mean())
        for mode in ("truthful","partial","adaptive"):
            r["typed_"+mode]=100*float(e.loc[e.attack.eq("compromise")&e["mode"].eq(mode),"typed"].mean())
        e["model"]=name;e["phase"]=phase;e["condition"]=condition
        return r,e
    calrows=[result(d,p,k)[0] for d,p,k in zip(frames,ps,CAL)]
    del frames,ps
    (out/"cuts.json").write_text(json.dumps(dict(run=run,name=name,cuts=cut,
        train={k:seed_for(run,k) for k in TRAIN} if name not in FROZEN else None,cal={k:seed_for(run,k) for k in CAL} if name not in FROZEN else None,source_run=46188513988 if name in FROZEN else None,test_seed=seed_for(run,TEST[0]),
        cal_raw=E.RAW_CAL,cal_notice=E.NOTICE_CAL),indent=2))
    if calrows:pd.DataFrame(calrows).to_csv(out/"calibration.csv",index=False)
    rows=[];eps=[];ref=None
    for phase in TEST:
        pair=json.loads((root/f"robust-score-{run}-{phase}"/"pair.json").read_text())
        d,p=read(root,run,phase,name)
        key=d[E.N.META].copy()
        if ref is None:ref=(pair["background_digest"],pair["truth"],key)
        else:
            assert ref[0]==pair["background_digest"] and ref[1]==pair["truth"]
            pd.testing.assert_frame_equal(ref[2],key)
        r,e=result(d,p,phase);rows.append(r);eps.append(e)
        print("TEST",run,name,r["condition"],r["episode_recall"],r["rec_truthful"],r["raw_day"],r["budget_ok"],flush=True)
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)
    pd.concat(eps,ignore_index=True).to_csv(out/"episodes.csv",index=False)

def main():
    a=argparse.ArgumentParser()
    a.add_argument("command",choices=("world","fit","score","evaluate"))
    a.add_argument("--root",type=Path);a.add_argument("--models",type=Path);a.add_argument("--config",type=Path);a.add_argument("--reference",type=Path)
    a.add_argument("--run",type=int,required=True,choices=E.RUNS);a.add_argument("--phase",choices=PHASES)
    a.add_argument("--group",choices=GROUPS);a.add_argument("--name",choices=ALL)
    a.add_argument("--output",type=Path,required=True)
    q=a.parse_args();q.output.mkdir(parents=True,exist_ok=True)
    if q.command=="world":world(q.run,q.phase,q.config,q.output)
    elif q.command=="fit":fit(q.root,q.run,q.group,q.output)
    elif q.command=="score":score(q.root,q.models,q.run,q.phase,q.output,q.reference)
    else:evaluate(q.root,q.run,q.name,q.output)
if __name__=="__main__":main()
