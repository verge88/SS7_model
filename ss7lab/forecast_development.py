"""v0.13: normal-only multivariate conditional prediction.

No scenario labels, audit counters, node IDs or absolute time used as model
inputs. All fitting uses benign-only TRAIN networks. Current KIE of the
target is an observation to be predicted, never a predictor.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import Ridge
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from . import detectors as D
from . import temporal_development as T
from . import normalized_development as N
from . import tail_development as V
from . import sequential_development as S
from . import episode_development as E
from . import graph_development as G
from . import contrast_development as L
from . import hybrid_development as H
from .network import OPS

TRAIN=tuple(range(43001,43009))
CAL=tuple(range(43101,43109))
TEST=tuple(range(43201,43209))
assert len(set(TRAIN+CAL+TEST))==24
assert not set(TRAIN+CAL+TEST)&set(L.TRAIN+L.CAL+L.TEST+G.CAL+G.TEST+E.TRAIN+E.CAL+E.TEST+N.TRAIN+N.CAL+N.TEST)
ROLES=V.ROLES
ARMS=("own","graph")
CANDIDATES=("frozen_recal","forecast_own","forecast_graph","forecast_graph3")
HEADS=N.HEADS
W=10
HISTORY=60

def neighbor_mean(d,x,adj):
    wide=pd.DataFrame({"n":d.nid,"t":d.t,"x":x}).pivot(index="t",columns="n",values="x")
    nodes=list(wide);mat=wide.to_numpy(float);out=np.full_like(mat,np.nan)
    for j,n in enumerate(nodes):
        idx=[nodes.index(k) for k in adj[str(n)] if k in nodes and k!=n]
        if not idx:continue
        a=mat[:,idx];cnt=np.isfinite(a).sum(1)
        out[:,j]=np.divide(np.nansum(a,axis=1),cnt,out=np.full(len(a),np.nan),where=cnt>0)
    return pd.Series(out[wide.index.get_indexer(d.t),wide.columns.get_indexer(d.nid)],index=d.index)

def matrices(d,adj):
    """Predict 5-minute service mix and volumes from strictly earlier own
    measurements, optionally current neighboring traffic. A long reference
    window excludes the whole target interval. Missing reports are masked.
    """
    g=D.groups(d);fresh=d.kie_received.eq(1)&d.kie_age.eq(0)
    xs={};gs={};ys={}
    for direction in ("in","out"):
        cols=["reported_"+direction+"_"+op for op in OPS]
        count=np.expm1(d[cols].astype(float)).where(fresh,axis=0)
        # sums of message counts; log transform only after aggregation
        recent=count.groupby(g,sort=False).transform(lambda s:s.rolling(W,min_periods=W).sum())
        prior=count.groupby(g,sort=False).shift(W)
        base=prior.groupby(g,sort=False).transform(lambda s:s.rolling(HISTORY,min_periods=30).mean())*W
        short=prior.groupby(g,sort=False).transform(lambda s:s.rolling(W,min_periods=W).sum())
        total=recent.sum(axis=1,min_count=len(cols));bt=base.sum(axis=1,min_count=len(cols))
        st=short.sum(axis=1,min_count=len(cols))
        for op,c in zip(OPS,cols):
            for kind,cur,old,lag in (
                ("volume",np.log1p(recent[c]),np.log1p(base[c]),np.log1p(short[c])),
                ("mix",np.log((recent[c]+.5)/(total+3)),np.log((base[c]+.5)/(bt+3)),
                 np.log((short[c]+.5)/(st+3)))):
                key=direction+"_"+op+"_"+kind
                # predict the change relative to own historical baseline.
                ys[key]=(cur-old).to_numpy(np.float32)
                xs[key+"_base"]=old.to_numpy(np.float32)
                xs[key+"_lag"]=(lag-old).to_numpy(np.float32)
                gs[key+"_neighbor"]=neighbor_mean(d,cur-old,adj).to_numpy(np.float32)
        xs[direction+"_total_base"]=np.log1p(bt).to_numpy(np.float32)
        xs[direction+"_total_lag"]=(np.log1p(st)-np.log1p(bt)).to_numpy(np.float32)
    y=pd.DataFrame(ys,index=d.index);own=pd.DataFrame(xs,index=d.index);graph=pd.concat([own,pd.DataFrame(gs,index=d.index)],axis=1)
    valid=fresh.to_numpy()&np.isfinite(y.to_numpy()).all(1)&np.isfinite(own.to_numpy()).all(1)
    return own,graph,y,valid

def load(root,seed):
    path=root/f"world-{seed}"
    tr=json.loads((path/"transport.json").read_text())
    d=pd.read_pickle(path/"observed.pkl").sort_values(["nid","t"]).reset_index(drop=True)
    own,graph,y,valid=matrices(d,tr["adjacency"])
    ix=d.t>=D.WARM
    return (d.loc[ix,N.META].reset_index(drop=True),own.loc[ix].reset_index(drop=True),
            graph.loc[ix].reset_index(drop=True),y.loc[ix].reset_index(drop=True),valid[ix])

def scaler(x):
    x=np.asarray(x,float);x[~np.isfinite(x)]=np.nan
    center=np.nanmedian(x,axis=0);lo,hi=np.nanpercentile(x,[10,90],axis=0)
    center=np.where(np.isfinite(center),center,0.)
    scale=np.where(np.isfinite(hi-lo),np.maximum((hi-lo)/2.563,.05),1.)
    return center,scale

def transform(x,center,scale):
    z=(np.asarray(x,float)-center)/scale
    return np.clip(np.where(np.isfinite(z),z,0.),-12,12)

def fit(root,out,arm):
    all_data={r:[] for r in ROLES};columns=None;targets=None
    for s in TRAIN:
        d,o,g,y,valid=load(root,s)
        assert d.episode.lt(0).all(),"training must be benign-only"
        x=o if arm=="own" else g
        if columns is None:columns=list(x);targets=list(y)
        assert list(x)==columns and list(y)==targets
        for role in ROLES:
            ix=np.flatnonzero(valid&d.role.eq(role).to_numpy())
            ix=np.random.default_rng(s).choice(ix,min(6000,len(ix)),replace=False)
            assert len(ix)>=100
            all_data[role].append((s,x.iloc[ix].to_numpy(np.float32),y.iloc[ix].to_numpy(np.float32)))
            print("NORMAL_SAMPLE",arm,s,role,len(ix),flush=True)
    models={};report=[]
    for role,items in all_data.items():
        # Separate worlds for fitting regression and estimating residual
        # covariance; no in-sample residual shrinkage.
        a=items[:6];b=items[6:]
        x=np.concatenate([q[1] for q in a]);y=np.concatenate([q[2] for q in a])
        cx,sx=scaler(x);cy,sy=scaler(y)
        model=Ridge(alpha=200.)
        model.fit(transform(x,cx,sx),transform(y,cy,sy))
        xx=np.concatenate([q[1] for q in b]);yy=np.concatenate([q[2] for q in b])
        residual=(yy-cy)/sy-model.predict(transform(xx,cx,sx))
        cov=LedoitWolf().fit(residual)
        models[role]=(cx,sx,cy,sy,model,cov.location_,cov.precision_)
        report.append(dict(role=role,fit_rows=len(x),cov_rows=len(xx),shrinkage=float(cov.shrinkage_),
            residual_rms=float(np.sqrt(np.mean(residual**2)))))
        print("FIT",arm,report[-1],flush=True)
    joblib.dump((columns,targets,models),out/(arm+".joblib"),compress=2)
    pd.DataFrame(report).to_csv(out/"fit.csv",index=False)
    (out/"features.json").write_text(json.dumps(dict(arm=arm,train=TRAIN,predictors=columns,targets=targets,
        regression_train=TRAIN[:6],covariance_train=TRAIN[6:]),indent=2))

def residual_score(e,mu,precision):
    z=np.asarray(e,float)-mu
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",z,precision,z,optimize=True),0.))

def predict(d,x,y,valid,model):
    cols,targets,models=model
    assert list(x)==cols and list(y)==targets
    out=np.full(len(d),-1e6,dtype=np.float64)
    for role,(cx,sx,cy,sy,m,mu,precision) in models.items():
        ix=np.flatnonzero(valid&d.role.eq(role).to_numpy())
        if len(ix):
            e=(y.iloc[ix].to_numpy()-cy)/sy-m.predict(transform(x.iloc[ix].to_numpy(),cx,sx))
            out[ix]=residual_score(e,mu,precision)
    assert np.isfinite(out).all()
    return out

def score(root,seed,frozen,models,prior,forecastmodels,out):
    V.save_scores(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed)
    meta,o,g,y,valid=load(root,seed);assert meta.equals(d)
    for arm,x in (("own",o),("graph",g)):
        p["forecast:"+arm]=predict(d,x,y,valid,joblib.load(forecastmodels/arm/(arm+".joblib")))
    p["forecast:smooth"]=L.smooth(d,p["forecast:graph"])
    np.savez_compressed(out/"scores.npz",**p)
    print("FORECAST_SCORED",seed,len(d),flush=True)

def variants(p):
    old={h:p["frozen:"+h] for h in HEADS}
    return {"normalized_frozen":old,"v11_frozen":old,"frozen_recal":old,
            "local_frozen":{"all":p["local"]},"local_recal":{"all":p["local"]},
            "forecast_own":dict(old,compromise_behavior=p["forecast:own"]),
            "forecast_graph":dict(old,compromise_behavior=p["forecast:graph"]),
            "forecast_graph3":dict(old,compromise_behavior=p["forecast:smooth"])}

def evaluate(root,prior,prior11,out):
    saved=json.loads((prior/"selection.json").read_text())["cuts"]
    v11=json.loads((prior11/"selection.json").read_text())
    assert v11["selected"]=="frozen_recal"
    cuts={"normalized_frozen":saved["selected"],"v11_frozen":v11["cuts"]["selected"],
          "local_frozen":saved["local_extended"]}
    cal=[V.read(root,s) for s in CAL];frames=[d for d,p in cal];ps=[variants(p) for d,p in cal];del cal
    logs={};results={}
    for n in CANDIDATES+("local_recal",):
        cuts[n],results[n],logs[n]=E.choose(frames,[p[n] for p in ps],n)
        print("CAL_VARIANT",n,results[n],flush=True)
    chosen=max(CANDIDATES,key=lambda n:S.objective(results[n]));cuts["selected"]=cuts[chosen]
    (out/"selection.json").write_text(json.dumps(dict(train=TRAIN,cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs,normal_only=True),indent=2))
    print("SELECTED",chosen,results[chosen],flush=True);del frames,ps
    rows=[];eps=[];alerts=[];diag=[];trans=[];tails=[]
    for s in TEST:
        d,raw=V.read(root,s);p=variants(raw);p["selected"]=p[chosen]
        tr=json.loads((root/f"score-{s}"/"transport.json").read_text())
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for n,c in cuts.items():
            m,e,a=T.measure(d,p[n],c,n,s);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            if n.startswith("forecast_") or (n=="selected" and chosen.startswith("forecast_")):
                for item in e:
                    if item.get("head")=="compromise_behavior":item["typed"]=0
            rows.append(m);eps.extend(e);alerts.extend(a);diag.extend(E.diagnostics(d,p[n],c,e,n,s))
            if "compromise_behavior" in p[n]:
                for role in ROLES:
                    ix=d.role.eq(role).to_numpy()&T.usable(d,"compromise_behavior")
                    y=T.truth(d,"compromise_behavior")[ix]
                    z=p[n]["compromise_behavior"][ix]
                    if len(np.unique(y))==2:
                        tails.append(dict(seed=s,model=n,role=role,auc=roc_auc_score(y,z),
                            pauc=roc_auc_score(y,z,max_fpr=.001)))
            print("TEST",s,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps);dg=pd.DataFrame(diag)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    detail=e[e.attack=="compromise"].groupby(["model","role","mode","severity"]).detected.agg(["count","sum","mean"]).reset_index()
    why=dg[(dg.attack=="compromise")&(dg["mode"]=="truthful")].groupby(["model","reason"]).size().unstack(fill_value=0).reset_index()
    tail=pd.DataFrame(tails);tail_summary=tail.groupby(["model","role"])[["auc","pauc"]].mean().reset_index()
    pairs=[H.paired(e,"forecast_graph","forecast_own")]+[H.paired(e,"selected",b) for b in ("local_recal","v11_frozen","frozen_recal")]
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),("compromise",comp),
                ("compromise_detail",detail),("alerts",pd.DataFrame(alerts)),("diagnostics",dg),("truthful_misses",why),
                ("tail_by_world",tail),("tail_by_role",tail_summary),("paired",pd.DataFrame(pairs)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nTRUTHFUL_MISSES\n",why.to_string(index=False),
          "\nTAIL_BY_ROLE\n",tail_summary.to_string(index=False),"\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("train","score","evaluate"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--arm",choices=ARMS);p.add_argument("--seed",type=int)
    for n in ("frozen","models","prior","prior11","forecastmodels"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":fit(a.root,a.output,a.arm)
    elif a.mode=="score":score(a.root,a.seed,a.frozen,a.models,a.prior,a.forecastmodels,a.output)
    else:evaluate(a.root,a.prior,a.prior11,a.output)
if __name__=="__main__":main()
