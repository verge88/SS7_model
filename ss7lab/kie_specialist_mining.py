"""v0.44: supervised mode-specialized defensive classifiers and hard normal mining.
No simulator changes or privileged observations. Mode labels only in TRAIN.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier
from . import kie_independent_pilot as K
from . import expanded_multiseed as E
from . import adaptive_fusion as A
from . import empirical_calibration as V
from . import robust_processor as R
from . import ml_baseline_benchmark as B
from . import hybrid_cascade_benchmark as C

RUNS=K.RUNS
TRAIN=K.TRAIN
CAL=K.CAL
CONDS=K.CONDS
TEST=K.TEST
PHASES=TRAIN+CAL+TEST
GROUPS=("pooled_uniform","split_uniform","split_hard","split_trees")
NAMES=("Corroborated Recalibrated","Pooled HGB","Split HGB","Hard-negative HGB","Hard-negative Ensemble")
DIAGS=("raw","pooled","split","hard","ensemble")
ROLES=R.R.ROLES
MODES=("all","truthful","distorted")

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 94000+100*(TRAIN+CAL).index(phase)+run if phase in TRAIN+CAL else 95000+run

def params(run,phase):return K.params(run,phase)

def world(run,phase,config,out):
    seed=seed_for(run,phase);c,scale,noise=params(run,phase)
    slot=(TRAIN+CAL).index(phase) if phase in TRAIN+CAL else 8
    d,eps,m=V.S.simulate(seed,hours=24,profile=E.PROFILES[(run-1+slot)%3],replay=True,node_processing=True,
        processing_telemetry=True,holding_sampler=V.sampler(config),processor_extra_scale=scale,benign_processor_noise=noise)
    m.update(condition=c,extra_scale=scale,background_noise=noise)
    V.save_world(d,eps,m,out/f"world-{seed}")
    print("WORLD",run,phase,seed,len(d),flush=True)

def load(root,reference,run,phase):
    s=seed_for(run,phase);d=E.Q.load(root,s)
    c=B.full_columns(d);m=d[E.N.META].copy()
    m["kie_received"]=d.kie_received.to_numpy();m["kie_age"]=d.kie_age.to_numpy()
    x=B.array(d,c);nc=C.no_proc(c)
    assert not any("proc_" in k or k.startswith(("processor_","tap_","sensor_","local_","norm_local_")) for k in nc)
    assert not set(nc)&set(E.N.META)
    z=x[:,[c.index(k) for k in nc]]
    a=A.adaptive(d);ac=nc+list(a.columns)
    adaptive=np.concatenate((z,a.to_numpy()),axis=1);adaptive[~np.isfinite(adaptive)]=np.nan
    p=K.base_scores(m,x,c,adaptive,ac,reference)
    del d,x,a,adaptive
    assert int(m.seed.iloc[0])==s
    return m,z,nc,p

def fresh(d):return (d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy()

def selections(d,score,seed,per_role=1250):
    """Same positives and same per-role normal quota across the two arms."""
    assert per_role%2==0 and np.isfinite(score).all()
    ok=fresh(d);pos=np.flatnonzero(ok&d.episode.ge(0).to_numpy())
    normal=d.episode.lt(0).to_numpy();rng=np.random.default_rng(seed)
    uniform=[pos];hard=[pos]
    for r in ROLES:
        ix=np.flatnonzero(ok&normal&d.role.eq(r).to_numpy())
        n=min(per_role,len(ix));half=n//2
        order=rng.permutation(ix);common=order[:half];rest=order[half:]
        # Randomize ties independently of node/time ordering.
        high=rest[np.argsort(-score[rest],kind="stable")[:n-half]]
        uniform.append(np.concatenate((common,rest[:n-half])))
        hard.append(np.concatenate((common,high)))
    a=np.sort(np.concatenate(uniform));b=np.sort(np.concatenate(hard))
    assert len(a)==len(b) and len(np.unique(a))==len(a) and len(np.unique(b))==len(b)
    return a,b

def targets(d):
    comp=d.episode.ge(0)&d.attack.eq("compromise")
    return np.column_stack((comp,comp&d["mode"].eq("truthful"),comp&d["mode"].isin(("partial","adaptive")))).astype(np.int8)

def prepare(root,reference,run,phase,out):
    assert phase in TRAIN
    d,z,cols,p=load(root,reference,run,phase)
    a,b=selections(d,p["compromise_behavior"],seed_for(run,phase))
    y=targets(d);idx=np.union1d(a,b);q=d.iloc[idx]
    np.savez_compressed(out/"sample.npz",x=z[idx],y=y[idx],episode=q.episode.to_numpy(int),
        role=q.role.to_numpy(str),uniform=np.isin(idx,a),hard=np.isin(idx,b))
    (out/"schema.json").write_text(json.dumps(dict(seed=seed_for(run,phase),cols=cols,run=run,phase=phase,
        uniform=len(a),hard=len(b),uniform_normal_mean=float(p["compromise_behavior"][a[d.episode.to_numpy()[a]<0]].mean()),
        hard_normal_mean=float(p["compromise_behavior"][b[d.episode.to_numpy()[b]<0]].mean())),indent=2))
    print("TRAIN SAMPLE",run,phase,len(a),len(b),flush=True)

def weights(y,ep):
    """Equal positive episode weight; negatives 80% normal and 20% other
    labeled episodes when both are available. Balance the two targets."""
    y=np.asarray(y);ep=np.asarray(ep);w=np.zeros(len(y),float)
    assert set(np.unique(y))=={0,1}
    normal=(y==0)&(ep<0);other=(y==0)&(ep>=0);pos=y==1
    assert normal.any() and pos.any()
    w[normal]=(.8 if other.any() else 1.)/normal.sum()
    for mask,mass in ((other,.2),(pos,1.)):
        if mask.any():
            u,c=np.unique(ep[mask],return_counts=True)
            w[mask]=mass/(len(u)*c[np.searchsorted(u,ep[mask])])
    return C.balance(y,w)

def fit(root,run,group,out):
    xs=[];ys=[];es=[];rs=[];cols=None
    for i,phase in enumerate(TRAIN):
        q=root/f"kie44-train-{run}-{phase}"
        j=json.loads((q/"schema.json").read_text());assert j["seed"]==seed_for(run,phase)
        if cols is None:cols=j["cols"]
        assert cols==j["cols"]
        with np.load(q/"sample.npz",allow_pickle=False) as a:
            keep=a["hard"] if group in ("split_hard","split_trees") else a["uniform"]
            ep=a["episode"][keep].copy();ep[ep>=0]+=100000*i
            xs.append(a["x"][keep]);ys.append(a["y"][keep]);es.append(ep);rs.append(a["role"][keep])
    x=np.concatenate(xs);y=np.concatenate(ys);ep=np.concatenate(es);role=np.concatenate(rs);del xs,ys,es,rs
    im=SimpleImputer(strategy="median",keep_empty_features=True).fit(x)
    x=im.transform(x).astype(np.float32,copy=False)
    models={};details=[]
    heads=(0,) if group=="pooled_uniform" else (1,2)
    for r in ROLES:
        i=np.flatnonzero(role==r);assert len(i)>0
        for h in heads:
            v=y[i,h];w=weights(v,ep[i])
            if group=="split_trees":
                model=ExtraTreesClassifier(n_estimators=80,max_depth=16,min_samples_leaf=10,max_features='sqrt',n_jobs=2,random_state=96000+run)
            else:model=E.hgb(96000+run)
            model.fit(x[i],v,sample_weight=w)
            models[r,MODES[h]]=model
            details.append(dict(role=r,head=MODES[h],rows=len(i),positives=int(v.sum()),positive_episodes=len(np.unique(ep[i][v==1]))))
    joblib.dump(dict(cols=cols,im=im,models=models),out/"model.joblib",compress=2)
    (out/"fit.json").write_text(json.dumps(dict(group=group,run=run,features=cols,details=details),indent=2))
    print("FIT",run,group,len(y),len(cols),details,flush=True)

def predict(d,z,cols,b):
    assert cols==b["cols"]
    a=b["im"].transform(z).astype(np.float32,copy=False);v=np.zeros((len(d),3),float)
    for (r,head),model in b["models"].items():
        i=np.flatnonzero(fresh(d)&d.role.eq(r).to_numpy())
        if len(i):v[i,MODES.index(head)]=np.concatenate([model.predict_proba(a[i[j:j+4096]])[:,1] for j in range(0,len(i),4096)])
    assert np.isfinite(v).all()
    return v

def score(root,reference,models,run,phase,out):
    d,z,cols,p=load(root,reference,run,phase)
    values=[]
    for group in GROUPS:
        b=joblib.load(models/f"kie44-fit-{run}-{group}"/"model.joblib")
        values.append(predict(d,z,cols,b));del b
    del z
    raw=p["compromise_behavior"]
    pooled=values[0][:,0];split=values[1][:,1:].max(1);hard=values[2][:,1:].max(1)
    # Average within each target before combining the distinct experts.
    ensemble=((values[2][:,1:]+values[3][:,1:])*.5).max(1)
    vs=[raw,pooled,split,hard,ensemble]
    scores={name:dict(p,compromise_behavior=np.maximum(raw,v)) for name,v in zip(NAMES,vs)}
    d.to_pickle(out/"meta.pkl")
    np.savez_compressed(out/"scores.npz",**{n+"::"+h:v for n,q in scores.items() for h,v in q.items()})
    q=root/f"world-{seed_for(run,phase)}";m=json.loads((q/"transport.json").read_text())
    truth=json.loads((q/"truth.json").read_text())
    (out/"pair.json").write_text(json.dumps(dict(digest=m["background_digest"],truth=truth)))
    if phase in TEST:
        rows=[]
        for group,v in zip(DIAGS,vs):rows+=K.diag(d,v,run,phase,group)
        pd.DataFrame(rows).to_csv(out/"diagnostic.csv",index=False)
    print("SCORE",run,phase,len(d),flush=True)

def read(root,run,phase,name):
    q=root/f"kie44-score-{run}-{phase}"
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
    (out/"cuts.json").write_text(json.dumps(dict(run=run,name=name,cuts=cut,train=[seed_for(run,k) for k in TRAIN],
        cal=[seed_for(run,k) for k in CAL],test=seed_for(run,TEST[0]),cal_raw=8,cal_notice=1),indent=2))
    rows=[];eps=[];ref=None
    for phase in TEST:
        pair=json.loads((root/f"kie44-score-{run}-{phase}"/"pair.json").read_text())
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
    a.add_argument("command",choices=("world","prepare","fit","score","evaluate"))
    a.add_argument("--root",type=Path);a.add_argument("--reference",type=Path);a.add_argument("--models",type=Path);a.add_argument("--config",type=Path)
    a.add_argument("--run",type=int,required=True,choices=RUNS);a.add_argument("--phase",choices=PHASES)
    a.add_argument("--name",choices=NAMES);a.add_argument("--group",choices=GROUPS)
    a.add_argument("--output",type=Path,required=True)
    q=a.parse_args();q.output.mkdir(parents=True,exist_ok=True)
    if q.command=="world":world(q.run,q.phase,q.config,q.output)
    elif q.command=="prepare":prepare(q.root,q.reference,q.run,q.phase,q.output)
    elif q.command=="fit":fit(q.root,q.run,q.group,q.output)
    elif q.command=="score":score(q.root,q.reference,q.models,q.run,q.phase,q.output)
    else:evaluate(q.root,q.run,q.name,q.output)
if __name__=="__main__":main()
