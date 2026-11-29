"""v0.43 causal multi-scale score aggregation with role-normalized tails.
Frozen KIE classifiers, no CPU telemetry in compromise scores and no new
observation mechanisms. Old v0.42 CAL is reference development data only.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import kie_independent_pilot as K
from . import expanded_multiseed as E
from . import adaptive_fusion as A
from . import empirical_calibration as V
from . import robust_processor as R
from . import ml_baseline_benchmark as B
from . import hybrid_cascade_benchmark as C
from . import detectors as D

RUNS=K.RUNS
CAL=K.CAL
CONDS=K.CONDS
TEST=K.TEST
PHASES=CAL+TEST
NAMES=("Corroborated Recalibrated","Role Tail","Temporal Tail","Multi-scale Fusion")
GROUPS=("raw","role_tail","temporal_tail","fusion")
WINDOWS=(1,10,30)

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 92000+100*CAL.index(phase)+run if phase in CAL else 93000+run

def params(run,phase):
    return K.params(run,phase)

def fresh(d):
    return (d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy()

def windows(d,p):
    """Past and present only; discard incomplete histories and reset on gaps."""
    v=np.asarray(p,dtype=float);ok=fresh(d)&np.isfinite(v)
    assert len(v)==len(d) and np.all(v[ok]>=0) and np.all(v[ok]<=1)
    g=(d.nid.ne(d.nid.shift())|d.t.ne(d.t.shift()+1)|~pd.Series(ok,index=d.index)|~pd.Series(ok,index=d.index).shift(fill_value=False)).cumsum()
    q=pd.Series(np.where(ok,v,np.nan),index=d.index)
    out={1:q.to_numpy()}
    for n in WINDOWS[1:]:
        out[n]=q.groupby(g,sort=False).transform(lambda s:s.rolling(n,min_periods=n).mean()).to_numpy()
    return out

def fit_reference(root,run,out):
    pools={(r,n):[] for r in R.R.ROLES for n in WINDOWS}
    for phase in K.CAL:
        d,p=K.read(root,run,phase,K.NAMES[3])
        v=windows(d,p["compromise_behavior"])
        # Reference windows must consist entirely of known normal labels.
        # This exclusion is reference fitting only, not a feature at inference.
        g=D.groups(d)
        normal=d.episode.lt(0)
        for n in WINDOWS:
            clean=normal.groupby(g,sort=False).transform(lambda s:s.rolling(n,min_periods=n).sum()).eq(n).to_numpy()
            for r in R.R.ROLES:
                keep=clean&d.role.eq(r).to_numpy()&np.isfinite(v[n])
                pools[r,n].append(v[n][keep])
    dist={f"{r}::{n}":np.sort(np.concatenate(pools[r,n])) for r,n in pools}
    assert all(len(a)>=1000 and np.isfinite(a).all() for a in dist.values())
    np.savez_compressed(out/"reference.npz",**dist)
    (out/"reference.json").write_text(json.dumps(dict(run=run,source_run=46251552858,source_seeds=[K.seed_for(run,p) for p in K.CAL],counts={k:len(v) for k,v in dist.items()},windows=WINDOWS),indent=2))
    print("REFERENCE",run,{k:len(v) for k,v in dist.items()},flush=True)

def rank(v,a):
    # Conservative smoothed empirical CDF, plus monotone tie-breaking.
    # No distribution parameters learned from CAL or TEST.
    v=np.asarray(v,float);q=np.zeros(len(v),float)
    ok=np.isfinite(v);x=v[ok]
    q[ok]=(np.searchsorted(a,x,side="left")+.5*x)/(len(a)+1)
    return q

def transform(d,p,dist):
    vals=windows(d,p);z={n:np.zeros(len(d),float) for n in WINDOWS}
    for r in R.R.ROLES:
        i=np.flatnonzero(d.role.eq(r).to_numpy())
        for n in WINDOWS:z[n][i]=rank(vals[n][i],dist[f"{r}::{n}"])
    temporal=np.maximum(z[10],z[30])
    return [np.asarray(p,float),z[1],temporal,np.maximum(z[1],temporal)]

def world(run,phase,config,out):
    seed=seed_for(run,phase);c,scale,noise=params(run,phase)
    slot=CAL.index(phase) if phase in CAL else 4
    d,eps,m=V.S.simulate(seed,hours=24,profile=E.PROFILES[(run-1+slot)%3],replay=True,node_processing=True,
        processing_telemetry=True,holding_sampler=V.sampler(config),processor_extra_scale=scale,benign_processor_noise=noise)
    m.update(condition=c,extra_scale=scale,background_noise=noise)
    V.save_world(d,eps,m,out/f"world-{seed}")
    print("WORLD",run,phase,seed,len(d),flush=True)

def score(root,reference,dist_path,run,phase,out):
    seed=seed_for(run,phase);d=E.Q.load(root,seed)
    c=[k for k in B.full_columns(d) if not k.startswith(("stage_","txn_","edge_","sensor_","tap_"))]
    m=d[E.N.META].copy();m["kie_received"]=d.kie_received.to_numpy();m["kie_age"]=d.kie_age.to_numpy()
    x=B.array(d,c);nc=C.no_proc(c)
    a=A.adaptive(d);ac=nc+list(a.columns)
    z=np.concatenate((x[:,[c.index(k) for k in nc]],a.to_numpy()),axis=1)
    z[~np.isfinite(z)]=np.nan
    assert int(m.seed.iloc[0])==seed
    p=K.base_scores(m,x,c,z,ac,reference);del x,z,a,d
    with np.load(dist_path/"reference.npz",allow_pickle=False) as f:dist={k:f[k] for k in f.files}
    values=transform(m,p["compromise_behavior"],dist)
    scores={name:dict(p,compromise_behavior=v) for name,v in zip(NAMES,values)}
    assert all(np.isfinite(v).all() for q in scores.values() for v in q.values())
    m.to_pickle(out/"meta.pkl")
    np.savez_compressed(out/"scores.npz",**{n+"::"+h:v for n,q in scores.items() for h,v in q.items()})
    q=root/f"world-{seed}"
    tr=json.loads((q/"transport.json").read_text());truth=json.loads((q/"truth.json").read_text())
    (out/"pair.json").write_text(json.dumps(dict(digest=tr["background_digest"],truth=truth)))
    if phase in TEST:
        rows=[]
        for group,v in zip(GROUPS,values):
            # diag uses only labels for retrospective reporting, and its
            # original seed-independent condition mapping is unchanged.
            rows+=K.diag(m,v,run,phase,group)
        pd.DataFrame(rows).to_csv(out/"diagnostic.csv",index=False)
    print("SCORE",run,phase,len(m),flush=True)

def read(root,run,phase,name):
    q=root/f"kie43-score-{run}-{phase}"
    d=pd.read_pickle(q/"meta.pkl")
    with np.load(q/"scores.npz",allow_pickle=False) as z:p={k.split("::")[1]:z[k] for k in z.files if k.startswith(name+"::")}
    assert p and int(d.seed.iloc[0])==seed_for(run,phase)
    return d,p

def evaluate(root,run,name,out):
    E.RAW_CAL=8.;E.NOTICE_CAL=1.
    cal=[read(root,run,p,name) for p in CAL]
    frames=[d for d,p in cal];ps=[p for d,p in cal];del cal
    anchor=E.calibrate(frames,[{k:v for k,v in p.items() if k!="compromise_behavior"} for p in ps],"HGB + KIE")
    cut=E.calibrate(frames,ps,"Hybrid HGB-KIE",anchor)
    del frames,ps
    (out/"cuts.json").write_text(json.dumps(dict(run=run,name=name,cuts=cut,reference=[K.seed_for(run,k) for k in K.CAL],
        cal=[seed_for(run,k) for k in CAL],test=seed_for(run,TEST[0]),cal_raw=8,cal_notice=1),indent=2))
    rows=[];eps=[];ref=None
    for phase in TEST:
        pair=json.loads((root/f"kie43-score-{run}-{phase}"/"pair.json").read_text())
        d,p=read(root,run,phase,name);key=d[E.N.META].copy()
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
    a.add_argument("command",choices=("reference","world","score","evaluate"))
    a.add_argument("--root",type=Path);a.add_argument("--reference",type=Path);a.add_argument("--dist",type=Path);a.add_argument("--config",type=Path)
    a.add_argument("--run",type=int,required=True,choices=RUNS);a.add_argument("--phase",choices=PHASES);a.add_argument("--name",choices=NAMES)
    a.add_argument("--output",type=Path,required=True)
    q=a.parse_args();q.output.mkdir(parents=True,exist_ok=True)
    if q.command=="reference":fit_reference(q.root,q.run,q.output)
    elif q.command=="world":world(q.run,q.phase,q.config,q.output)
    elif q.command=="score":score(q.root,q.reference,q.dist,q.run,q.phase,q.output)
    else:evaluate(q.root,q.run,q.name,q.output)
if __name__=="__main__":main()
