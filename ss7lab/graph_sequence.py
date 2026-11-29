"""v0.40: causal graph residuals and sequential evidence for offline defense.
Only authenticated KIE reports and configured monitored adjacency are used.
The simulator, scenarios, calibration reference and alarm semantics are unchanged.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from . import adaptive_fusion as A
from . import robust_processor as R
from . import expanded_multiseed as E
from . import empirical_calibration as V
from . import detectors as D
from . import ml_baseline_benchmark as B
from . import hybrid_cascade_benchmark as C
from .network import Topology,OPS

CONDS=A.CONDS
TEST=A.TEST
PHASES=R.TRAIN+R.CAL+TEST
NAMES=("Graph Hybrid","Sequential Graph Hybrid","Corroborated Recalibrated","Corroborated Hybrid","Adaptive Hybrid")
NEW=NAMES[:3]
OLD=NAMES[3:]
SIGNALS=("reported_log_in","reported_log_out","reported_imbalance","reported_drop")+tuple("peer_weighted_"+op for op in OPS)+tuple("peer_signed_"+op for op in OPS)

def seed_for(run,phase):
    return R.seed_for(run,phase) if phase in R.TRAIN+R.CAL else 81000+run

def world(run,phase,config,out):
    assert phase in TEST
    seed=seed_for(run,phase);c,scale,noise=A.params(run,phase)
    d,eps,m=V.S.simulate(seed,hours=24,profile=E.PROFILES[(run-1)%3],replay=True,node_processing=True,
        processing_telemetry=True,holding_sampler=V.sampler(config),processor_extra_scale=scale,benign_processor_noise=noise)
    m.update(condition=c,extra_scale=scale,background_noise=noise)
    V.save_world(d,eps,m,out/f"world-{seed}")
    print("WORLD",run,c,seed,len(d),flush=True)

def accumulate(x,groups,drift,decay,cap):
    """Leaky one-sided CUSUM-style statistic with resets on missing data/gaps."""
    x=np.asarray(x,float);groups=np.asarray(groups)
    y=np.zeros(len(x),np.float32);v=0.
    for i,a in enumerate(x):
        if i==0 or groups[i]!=groups[i-1] or not np.isfinite(a):v=0.
        if np.isfinite(a):v=min(cap,max(0.,decay*v+a-drift))
        y[i]=v
    return y

def adjacency(d,topo):
    nodes=np.sort(d.nid.unique());assert set(nodes)==set(topo.monitored)
    assert all(topo.nodes[int(n)].role==r for n,r in d[["nid","role"]].drop_duplicates().itertuples(index=False,name=None))
    ix={int(n):i for i,n in enumerate(nodes)}
    mat=np.zeros((len(nodes),len(nodes)),np.float32)
    for n in nodes:
        for p in topo.adj[int(n)]:
            if p in ix:mat[ix[int(n)],ix[p]]=1.
    assert np.all(mat==mat.T) and not mat.diagonal().any()
    return nodes,mat

def graph_features(d,topo):
    """Past-only local forecasts, same-window neighbor residuals and accumulation.
    The adjacency is static network configuration, not an input seed or label.
    Missing/freshness masks prevent use of stale reports.
    """
    g=D.groups(d);fresh=d.kie_received.eq(1)&d.kie_age.eq(0)
    nodes,mat=adjacency(d,topo);times=np.sort(d.t.unique())
    assert len(d)==len(nodes)*len(times)
    assert np.array_equal(d.nid.to_numpy(),np.repeat(nodes,len(times)))
    assert np.array_equal(d.t.to_numpy(),np.tile(times,len(nodes)))
    out={}
    for k in SIGNALS:
        x=d[k].astype(float).where(fresh)
        past=x.groupby(g,sort=False).shift(1)
        mu=past.groupby(g,sort=False).transform(lambda s:s.ewm(span=40,adjust=False,min_periods=10,ignore_na=True).mean())
        sd=past.groupby(g,sort=False).transform(lambda s:s.ewm(span=60,adjust=False,min_periods=15,ignore_na=True).std())
        floor=.02 if "weighted" in k or k.endswith("imbalance") else .15
        z=((x-mu)/(sd+floor+.05*mu.abs())).clip(-20,20)
        zv=z.to_numpy(float);q=zv.reshape(len(nodes),len(times))
        ok=np.isfinite(q);cnt=mat@ok.astype(np.float32)
        summed=mat@np.nan_to_num(q,nan=0.,posinf=0.,neginf=0.)
        neighbor=np.divide(summed,cnt,out=np.full(q.shape,np.nan),where=cnt>=1)
        delta=(q-neighbor).reshape(-1)
        out["st_"+k+"_innovation"]=zv
        out["st_"+k+"_neighbor_delta"]=np.clip(delta,-20,20)
        out["st_"+k+"_neighbor_support"]=cnt.reshape(-1)/np.maximum(mat.sum(1).repeat(len(times)),1)
        out["st_"+k+"_cusum"]=accumulate(np.abs(zv),g.to_numpy(),1.5,.9,25.)
    return pd.DataFrame(out,index=d.index).where(fresh,axis=0).astype(np.float32)

def load(root,run,phase):
    seed=seed_for(run,phase);d=E.Q.load(root,seed);c=B.full_columns(d)
    m=d[E.N.META].copy();m["kie_received"]=d.kie_received.to_numpy();m["kie_age"]=d.kie_age.to_numpy()
    a=A.adaptive(d);ac=list(a.columns)
    st=graph_features(d,Topology(seed));sc=list(st.columns)
    x=B.array(d,c)
    nc=C.no_proc(c);ix=[c.index(k) for k in nc]
    base=np.concatenate((x[:,ix],a.to_numpy()),axis=1)
    z=np.concatenate((x[:,ix],st.to_numpy()),axis=1)
    z[~np.isfinite(z)]=np.nan;base[~np.isfinite(base)]=np.nan
    assert int(m.seed.iloc[0])==seed and not any("proc_" in k or k.startswith(("processor_","tap_","local_","norm_local_")) for k in nc+sc)
    return m,x,c,base,nc+ac,z,nc+sc

def prepare(root,run,phase,out):
    d,x,c,base,bc,z,cols=load(root,run,phase);del x,base
    s=seed_for(run,phase);ix,_,_=E.sample(d,s,normal=2500)
    neg=np.flatnonzero(d.episode.lt(0).to_numpy())
    j=[i for i,k in enumerate(cols) if k.startswith("st_") and k.endswith("_cusum")]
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
        p=root/f"graph-train-{run}-{phase}"
        j=json.loads((p/"schema.json").read_text());assert j["seed"]==seed_for(run,phase)
        if cols is None:cols=j["cols"]
        assert cols==j["cols"]
        with np.load(p/"sample.npz",allow_pickle=False) as a:
            xs.append(a["x"]);ys.append(a["y"]);ws.append(a["w"])
    x=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(ws);del xs,ys,ws
    im=SimpleImputer(strategy="median",keep_empty_features=True).fit(x)
    x=im.transform(x).astype(np.float32,copy=False)
    comp=(y==B.LABELS.index("compromise")).astype(int)
    roles={}
    for role in R.R.ROLES:
        i=np.flatnonzero(x[:,cols.index("role_"+role)]==1)
        assert len(np.unique(comp[i]))==2
        roles[role]=E.fit_est(E.hgb(82000+run),x[i],comp[i],w[i])
    joblib.dump(dict(cols=cols,im=im,roles=roles),out/"model.joblib",compress=2)
    print("FIT",run,len(y),len(cols),flush=True)

def specialist(d,z,b,cols):
    assert b["cols"]==cols
    z=b["im"].transform(z).astype(np.float32,copy=False)
    a=np.zeros(len(d));fresh=(d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy()
    for role in R.R.ROLES:
        i=np.flatnonzero(d.role.eq(role).to_numpy()&fresh)
        if len(i):
            model=b["roles"][role]
            a[i]=np.concatenate([model.predict_proba(z[i[j:j+4096]])[:,1] for j in range(0,len(i),4096)])
    return a

def score(root,models,reference,run,phase,out):
    d,x,c,base,bc,z,cols=load(root,run,phase)
    b=joblib.load(reference/"full"/"model.joblib");assert b["cols"]==c
    full,_=R.predict(d,x,b);del b
    b=joblib.load(reference/"evidence"/"model.joblib");assert b["cols"]==c
    net,ev=R.predict(d,x,b);del b,x
    a=specialist(d,base,joblib.load(reference/"adaptive"/"model.joblib"),bc);del base
    new=specialist(d,z,joblib.load(models/"model.joblib"),cols);del z
    p=dict(full,compromise=net["compromise"])
    corr=np.maximum(ev,np.sqrt(a*net["compromise"]))
    graph=np.maximum(corr,new)
    # Score-level sequential statistic is computed only from new network scores;
    # freshness gaps reset it. It cannot change the alert or cooldown policy.
    fresh=(d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy()
    v=np.where(fresh,new,np.nan)
    acc=accumulate(v,D.groups(d).to_numpy(),.5,.9,4.)
    seq=np.where(fresh,1.-np.exp(-acc/1.5),0.)
    scores={NAMES[0]:dict(p,compromise_behavior=graph),
            NAMES[1]:dict(p,compromise_behavior=np.maximum(graph,seq)),
            NAMES[2]:dict(p,compromise_behavior=corr),
            NAMES[3]:dict(p,compromise_behavior=corr),
            NAMES[4]:dict(p,compromise_behavior=np.maximum(ev,a))}
    assert all(np.isfinite(v).all() for p in scores.values() for v in p.values())
    d.to_pickle(out/"meta.pkl")
    np.savez_compressed(out/"scores.npz",**{n+"::"+h:v for n,p in scores.items() for h,v in p.items()})
    m=json.loads((root/f"world-{seed_for(run,phase)}"/"transport.json").read_text())
    truth=json.loads((root/f"world-{seed_for(run,phase)}"/"truth.json").read_text())
    (out/"pair.json").write_text(json.dumps(dict(digest=m["background_digest"],truth=truth)))
    if phase in TEST:
        cuts={n:json.loads((reference/str(i)/"cuts.json").read_text())["cuts"] for n,i in zip(OLD,(1,0))}
        (out/"old_cuts.json").write_text(json.dumps(cuts))
    print("SCORE",run,phase,len(d),flush=True)

def read(root,run,phase,name):
    q=root/f"graph-score-{run}-{phase}"
    d=pd.read_pickle(q/"meta.pkl");assert int(d.seed.iloc[0])==seed_for(run,phase)
    with np.load(q/"scores.npz",allow_pickle=False) as z:p={k.split("::")[1]:z[k] for k in z.files if k.startswith(name+"::")}
    assert p
    return d,p

def evaluate(root,run,name,out):
    E.RAW_CAL=8.;E.NOTICE_CAL=1.
    if name in NEW:
        cal=[read(root,run,p,name) for p in R.CAL]
        frames=[d for d,p in cal];ps=[p for d,p in cal];del cal
        base=E.calibrate(frames,[{k:v for k,v in p.items() if k!="compromise_behavior"} for p in ps],"HGB + KIE")
        cut=E.calibrate(frames,ps,"Hybrid HGB-KIE",base)
        del frames,ps
    else:
        cut=json.loads((root/f"graph-score-{run}-{TEST[0]}"/"old_cuts.json").read_text())[name]
        for phase in TEST:assert cut==json.loads((root/f"graph-score-{run}-{phase}"/"old_cuts.json").read_text())[name]
    (out/"cuts.json").write_text(json.dumps(dict(run=run,name=name,cuts=cut,train=[seed_for(run,k) for k in R.TRAIN],cal=[seed_for(run,k) for k in R.CAL],test=seed_for(run,TEST[0]),cal_raw=8,cal_notice=1),indent=2))
    rows=[];eps=[];ref=None
    for phase in TEST:
        p=root/f"graph-score-{run}-{phase}"
        pair=json.loads((p/"pair.json").read_text())
        d,s=read(root,run,phase,name)
        key=d[E.N.META].copy()
        if ref is None:ref=(pair,key)
        else:
            assert ref[0]==pair
            pd.testing.assert_frame_equal(ref[1],key)
        r,e,_=E.measure(d,s,cut,"Hybrid HGB-KIE",run)
        c,scale,noise=A.params(run,phase)
        r.update(name=name,condition=c,phase=phase,extra_scale=scale,background_noise=noise)
        r["compromise_typed"]=100*float(e.loc[e.attack.eq("compromise"),"typed"].mean())
        for mode in ("truthful","partial","adaptive"):
            r["typed_"+mode]=100*float(e.loc[e.attack.eq("compromise")&e["mode"].eq(mode),"typed"].mean())
        e["model"]=name;e["condition"]=c;e["phase"]=phase
        rows.append(r);eps.append(e)
        print("TEST",run,name,c,r["episode_recall"],r["typed_truthful"],r["raw_day"],r["budget_ok"],flush=True)
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False);pd.concat(eps,ignore_index=True).to_csv(out/"episodes.csv",index=False)

def audit(root,run,config,out):
    """Post-hoc simulator-only counterfactual, excluded from fitting/calibration."""
    seed=seed_for(run,"test_zero")
    p=root/f"world-{seed}";d=pd.read_pickle(p/"observed.pkl").sort_values(["nid","t"]).reset_index(drop=True)
    prior=json.loads((p/"transport.json").read_text())
    shadow,eps,m=V.S.simulate(seed,hours=24,profile=E.PROFILES[(run-1)%3],replay=True,node_processing=True,
        processing_telemetry=True,holding_sampler=V.sampler(config),processor_extra_scale=0.,benign_processor_noise=False,without_truthful=True)
    assert m["background_digest"]==prior["background_digest"]
    shadow=shadow.sort_values(["nid","t"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(d[["nid","t","role"]],shadow[["nid","t","role"]])
    mask=d.attack.eq("compromise")&d["mode"].eq("truthful")
    assert mask.any() and shadow.loc[mask,"episode"].lt(0).all()
    pd.testing.assert_series_equal(d.loc[~mask,"episode"],shadow.loc[~mask,"episode"])
    cols=[k for k in SIGNALS if k in d]
    a=d[cols].to_numpy(float);b=shadow[cols].to_numpy(float)
    ok=np.isfinite(a)&np.isfinite(b)&(d.kie_received.eq(1)&shadow.kie_received.eq(1)&d.kie_age.eq(0)&shadow.kie_age.eq(0)).to_numpy()[:,None]
    # Compare selected measured signals; these distances describe only the
    # paired simulator. Shared transport RNG can alter other observations.
    change=np.abs(a-b)
    good=(d.episode.lt(0)&shadow.episode.lt(0)).to_numpy()
    scales=[]
    for j,k in enumerate(cols):
        v=a[good&ok[:,j],j];med=np.median(v) if len(v) else 0.
        scales.append(max(.02,1.4826*np.median(np.abs(v-med))) if len(v) else 1.)
    z=np.where(ok,change/np.asarray(scales),np.nan)
    def row(ix,kind,eid,role):
        valid=ok[ix];zz=z[ix];ch=change[ix]
        return dict(run=run,seed=seed,kind=kind,episode=eid,role=role,windows=len(ix),
            comparable=int(valid.sum()),changed_fraction=float(((ch>1e-8)&valid).sum()/max(valid.sum(),1)),
            mean_scaled_delta=float(np.nansum(zz)/max(valid.sum(),1)))
    rows=[]
    for eid,q in d.loc[mask].groupby("episode"):
        ix=q.index.to_numpy()
        rows.append(row(ix,"truthful",int(eid),q.role.iloc[0]))
    rows.append(row(np.flatnonzero(good),"normal", -1,"all"))
    assert len(rows)==9
    pd.DataFrame(rows).to_csv(out/"observability.csv",index=False)
    print("OBSERVABILITY",run,rows,flush=True)

def main():
    a=argparse.ArgumentParser()
    a.add_argument("command",choices=("world","prepare","fit","score","evaluate","audit"))
    a.add_argument("--root",type=Path);a.add_argument("--models",type=Path);a.add_argument("--reference",type=Path);a.add_argument("--config",type=Path)
    a.add_argument("--run",type=int,required=True,choices=E.RUNS);a.add_argument("--phase",choices=PHASES);a.add_argument("--name",choices=NAMES)
    a.add_argument("--output",type=Path,required=True)
    q=a.parse_args();q.output.mkdir(parents=True,exist_ok=True)
    if q.command=="world":world(q.run,q.phase,q.config,q.output)
    elif q.command=="prepare":prepare(q.root,q.run,q.phase,q.output)
    elif q.command=="fit":fit(q.root,q.run,q.output)
    elif q.command=="score":score(q.root,q.models,q.reference,q.run,q.phase,q.output)
    elif q.command=="audit":audit(q.root,q.run,q.config,q.output)
    else:evaluate(q.root,q.run,q.name,q.output)
if __name__=="__main__":main()
