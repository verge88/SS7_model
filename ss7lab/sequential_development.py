"""v0.8: multiscale persistent change evidence on observed KIE only."""
import argparse,json,math,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from . import detectors as D
from . import temporal_development as T
from . import normalized_development as N
from . import context_development as C
from . import tail_development as V
from . import hybrid_development as H
from .network import OPS

TRAIN=N.TRAIN
CAL=(38101,38102,38103,38104)
TEST=(38201,38202,38203,38204,38205,38206,38207,38208)
assert len(set(TRAIN+CAL+TEST))==len(TRAIN+CAL+TEST)
assert not set(CAL+TEST)&set(N.CAL+N.TEST+V.CAL+V.TEST+C.CAL+C.TEST+D.TRAIN+D.CAL+D.TEST+T.TEST+H.CAL+H.TEST)
WINDOWS=(6,18,36)
ANCHOR=120
CANDIDATES=("sequence_replace","sequence_add","sequence_add_scan")
HEADS=C.HEADS

def roll(x,g,w,kind="mean",minp=None):
    if minp is None:minp=max(3,w//2)
    return x.groupby(g,sort=False).transform(lambda s:getattr(s.rolling(w,min_periods=minp),kind)())

def sequence_features(d,arm):
    prefix="local_" if arm=="local" else "reported_"
    d=d.sort_values(["nid","t"]).reset_index(drop=True)
    g=D.groups(d)
    fresh=(d.kie_received.eq(1)&d.kie_age.eq(0)) if arm!="local" else pd.Series(True,index=d.index)
    out={}
    for role in V.ROLES:out["seq_role_"+role]=(d.role==role).astype(np.float32)
    signals={}
    # Feature values are observed log counts and bounded composition,
    # not planned incident volumes or identifiers.
    for direction in ("in","out"):
        cols=[prefix+direction+"_"+op for op in OPS]
        count=np.expm1(d[cols].astype(float)).where(fresh,axis=0)
        total=count.sum(axis=1,min_count=len(cols))
        signals[direction+"_total"]=np.log1p(total)
        for op,c in zip(OPS,cols):
            signals[direction+"_"+op+"_volume"]=np.log1p(count[c])
            share=(count[c]+.5)/(total+.5*len(cols))
            signals[direction+"_"+op+"_mix"]=np.log(share)
        for op in OPS:
            for field in ("pairs","top_share","entropy"):
                c=prefix+"context_"+direction+"_"+op+"_"+field
                if c in d:signals[direction+"_"+op+"_"+field]=d[c].astype(float).where(fresh)
    for k in ("imbalance","drop"):
        if prefix+k in d:signals[k]=d[prefix+k].astype(float).where(fresh)
    for k,x in signals.items():
        # Leave-one-out, contemporaneous role adjustment only at coordinator.
        # Apply to total and service volume, not mix/diversity measurements.
        versions=[("own",x)]
        if arm!="local" and (k.endswith("_total") or k.endswith("_volume")):
            s=x.groupby([d.t,d.role],sort=False)
            n=s.transform("count")-x.notna().astype(int)
            peer=(s.transform("sum")-x)/n.where(n>=2)
            versions.append(("relative",x-peer))
        for mode,v in versions:
            for w in WINDOWS:
                cur=roll(v,g,w)
                past=v.groupby(g,sort=False).shift(w)
                mu=roll(past,g,ANCHOR,minp=40)
                sd=roll(past,g,ANCHOR,"std",40)
                # Regularized baseline variance prevents near-zero count
                # variability from creating unbounded scores.
                scale=np.sqrt(sd*sd+.05**2)
                z=((cur-mu)/scale).clip(-20,20)
                out[f"seq_{mode}_{k}_{w}"]=z.to_numpy(np.float32)
    # Combine persistent evidence across services, retaining direction and
    # scale. A single high-volume service cannot dominate the entire statistic.
    scan=[]
    for mode in ("own","relative"):
        for w in WINDOWS:
            for direction in ("in","out"):
                keys=[f"seq_{mode}_{direction}_{op}_volume_{w}" for op in OPS]
                if not all(k in out for k in keys):continue
                a=np.column_stack([out[k] for k in keys])
                valid=np.isfinite(a).sum(axis=1);a=np.where(np.isfinite(a),a,0)
                pos=np.sort(np.maximum(a,0),axis=1)
                neg=np.sort(np.maximum(-a,0),axis=1)
                for name,val in (("positive",pos[:,-3:].mean(1)),("negative",neg[:,-3:].mean(1)),
                                 ("rms",np.sqrt((a*a).mean(1)))):
                    val=np.where(valid>=4,val,np.nan).astype(np.float32)
                    out[f"seq_aggregate_{mode}_{direction}_{w}_{name}"]=val
                    if name=="positive":scan.append(np.nan_to_num(val,nan=0.))
    z=np.max(np.column_stack(scan),axis=1);z[~fresh.to_numpy()]=0.
    out["seq_scan"]=z.astype(np.float32)
    out["seq_fresh"]=fresh.to_numpy(np.float32)
    result=pd.DataFrame(out,index=d.index)
    # Only current and past observed values. Role is permitted metadata;
    # neither absolute time nor episode metadata enters the model.
    assert not set(result)&set(N.META)
    return result

def load(root,seed,arm):
    d=pd.read_pickle(root/f"world-{seed}"/"observed.pkl").sort_values(["nid","t"]).reset_index(drop=True)
    x=sequence_features(d,arm)
    ix=d.t>=D.WARM
    return d.loc[ix,N.META].reset_index(drop=True),x.loc[ix].reset_index(drop=True)

def target(d,arm):
    if arm=="local":return d.episode.to_numpy()>=0,np.ones(len(d),bool)
    # Truthful episodes only for the behavioral channel. All other attack
    # classes are included as hard negatives; masked compromise excluded.
    return T.truth(d,"compromise_behavior").astype(bool),T.usable(d,"compromise_behavior")

def train(root,out,arm):
    X=[];Y=[];W=[];cols=None
    for s in TRAIN:
        d,x=load(root,s,arm);y,ok=target(d,arm)
        pos=np.flatnonzero(y&ok);neg=np.flatnonzero(~y&ok)
        # Uniform and tail negatives selected only from training observations.
        rng=np.random.default_rng(s)
        random=rng.choice(neg,min(7500,len(neg)),replace=False)
        hard=neg[np.argsort(-x.seq_scan.to_numpy()[neg],kind="stable")[:1800]]
        other=np.flatnonzero((d.episode.to_numpy()>=0)&~y&ok)
        ix=np.union1d(np.r_[pos,random,hard],other)
        q=x.iloc[ix];w=np.ones(len(ix))
        hit=y[ix];counts=d.iloc[ix[hit]].episode.value_counts()
        w[hit]=1/d.iloc[ix[hit]].episode.map(counts).to_numpy()
        w[~hit & np.isin(ix,hard)]*=2.
        # Equal aggregate positive weight per world before final balancing.
        w[hit]/=w[hit].sum();w[~hit]/=w[~hit].sum()
        if cols is None:cols=list(q)
        assert list(q)==cols
        X.append(q.to_numpy(np.float32));Y.append(hit.astype(int));W.append(w)
        print("SAMPLE",arm,s,len(ix),len(pos),len(hard),flush=True)
    x=np.concatenate(X);y=np.concatenate(Y);w=np.concatenate(W);w*=len(w)/w.sum()
    del X,Y,W
    x[~np.isfinite(x)]=np.nan
    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,
        l2_regularization=9,learning_rate=.065,early_stopping=False,random_state=38000)
    model.fit(x,y,sample_weight=w)
    joblib.dump((cols,model),out/(arm+".joblib"),compress=2)
    (out/"features.json").write_text(json.dumps(dict(arm=arm,train=TRAIN,features=cols,windows=WINDOWS,anchor=ANCHOR),indent=2))
    print("FIT",arm,len(x),len(cols),flush=True)

def score(root,seed,frozen,models,prior,seqmodels,out):
    # Reuse v0.7's exact frozen-score path; no learning on these worlds.
    V.save_scores(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed) if out.name=="score-"+str(seed) else (pd.read_pickle(out/"meta.pkl"),None)
    if p is None:
        with np.load(out/"scores.npz",allow_pickle=False) as z:p={k:z[k] for k in z.files}
    for arm in ("local","hierarchy"):
        meta,x=load(root,seed,arm);assert meta.equals(d)
        c,m=joblib.load(seqmodels/arm/(arm+".joblib"))
        a=x[c].to_numpy(np.float32,copy=True);a[~np.isfinite(a)]=np.nan
        p["seq_"+arm]=np.asarray(m.predict_proba(a)[:,1],np.float64)
        if arm=="hierarchy":
            p["seq_hierarchy"][x.seq_fresh.to_numpy()==0]=0.
            p["scan"]=x.seq_scan.to_numpy(np.float64)
        del x,a,meta
    assert all(np.isfinite(x).all() for x in p.values())
    np.savez_compressed(out/"scores.npz",**p)
    print("SEQUENCE_SCORED",seed,len(d),flush=True)

def variants(p):
    old={h:p["frozen:"+h] for h in HEADS}
    new={h:p["new:"+h] for h in HEADS}
    replace=dict(new,compromise_behavior=p["seq_hierarchy"])
    return {"normalized_frozen":old,"local_frozen":{"all":p["local"]},
            "local_sequence":{"all":p["seq_local"]},
            "sequence_replace":replace,
            "sequence_add":dict(new,compromise_sequence=p["seq_hierarchy"]),
            "sequence_add_scan":dict(new,compromise_sequence=p["seq_hierarchy"],behavior_scan=p["scan"])}

def measure(d,p,cuts,name,seed):
    # Preserve exact raw/notice budgets; map only the supervised sequence
    # head to compromise, never the untyped statistical scan.
    m,e,a=T.measure(d,p,cuts,name,seed)
    for x in e:
        if x.get("head")=="compromise_sequence" and x["attack"]=="compromise":x["typed"]=1
    return m,e,a

def result(frames,ps,cuts,name):
    metrics=[];eps=[]
    for d,p in zip(frames,ps):
        m,e,_=measure(d,p,cuts,name,int(d.seed.iloc[0]));metrics.append(m);eps.extend(e)
    e=pd.DataFrame(eps);by=e.groupby("attack").detected.mean()
    c=e[(e.attack=="compromise")&(e["mode"]=="truthful")]
    return dict(recall=float(e.detected.mean()),macro=float(by.mean()),worst=float(by.min()),
                truthful=float(c.detected.mean()),worst_raw=float(max(x["raw_day"] for x in metrics)),
                worst_notice=float(max(x["notice_day"] for x in metrics)),feasible=bool(all(x["budget_ok"] for x in metrics)))

def objective(r):
    return (r["recall"],r["macro"],r["worst"],r["truthful"],-r["worst_raw"])

def choose(frames,ps,name):
    keys=list(ps[0]);n=len(keys)
    weights=[np.full(n,1/n)]
    if n>1:
        target="compromise_sequence" if "compromise_sequence" in keys else "compromise_behavior"
        for mass in (.15,.30,.45):
            w=np.full(n,(1-mass)/(n-1));w[keys.index(target)]=mass;weights.append(w)
    best=None;log=[]
    for i,w in enumerate(weights):
        cuts=D.calibrate(frames,ps,w);r=result(frames,ps,cuts,name);assert r["feasible"]
        log.append(dict(index=i,cuts=cuts,weights=dict(zip(keys,map(float,w))),**r))
        if best is None or objective(r)>best[0]:best=(objective(r),cuts,r)
    # Exact constrained coordinate relaxation, reserve a small tail margin.
    c,r=best[1:];c=dict(c)
    for h in keys:
        best2=None
        for b in (3,6,10,14):
            v=max(D.cut(p[h][d.episode.to_numpy()<0],b,D.duration(d)) for d,p in zip(frames,ps))
            if v>=c[h]:continue
            q=dict(c);q[h]=v
            if not D.feasible(frames,ps,q,16.,D.NOTICE):continue
            rr=result(frames,ps,q,name)
            if objective(rr)>objective(r) and (best2 is None or objective(rr)>objective(best2[1])):best2=(q,rr)
        if best2 is not None:c,r=best2;log.append(dict(refined=h,cuts=dict(c),**r))
    assert D.feasible(frames,ps,c)
    return c,r,log

def evaluate(root,prior,out):
    old=json.loads((prior/"selection.json").read_text())["cuts"]
    cuts={"normalized_frozen":old["selected"],"local_frozen":old["local_extended"]}
    cal=[V.read(root,s) for s in CAL];frames=[d for d,p in cal];ps=[variants(p) for d,p in cal];del cal
    logs={};results={}
    for n in CANDIDATES+("local_sequence",):
        cuts[n],results[n],logs[n]=choose(frames,[p[n] for p in ps],n)
        print("CAL_VARIANT",n,results[n],flush=True)
    chosen=max(CANDIDATES,key=lambda n:objective(results[n]));cuts["selected"]=cuts[chosen]
    for p in ps:p["selected"]=p[chosen]
    calrows=[dict(model=n,**result(frames,[p[n] for p in ps],c,n)) for n,c in cuts.items()]
    assert all(x["feasible"] for x in calrows if not x["model"].endswith("_frozen"))
    pd.DataFrame(calrows).to_csv(out/"calibration.csv",index=False)
    (out/"selection.json").write_text(json.dumps(dict(train=TRAIN,cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs),indent=2))
    print("SELECTED",chosen,results[chosen],flush=True);del frames,ps
    rows=[];eps=[];alerts=[];trans=[]
    for s in TEST:
        d,p=V.read(root,s);p=variants(p);p["selected"]=p[chosen]
        tr=json.loads((root/f"score-{s}"/"transport.json").read_text());trans.append(tr)
        for n,c in cuts.items():
            m,e,a=measure(d,p[n],c,n,s);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a)
            print("TEST",s,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    detail=e[e.attack=="compromise"].groupby(["model","role","mode","severity"]).detected.agg(["count","sum","mean"]).reset_index()
    pairs=[H.paired(e,"selected",b) for b in ("local_frozen","local_sequence","normalized_frozen")]
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),("compromise",comp),
                ("compromise_detail",detail),("alerts",pd.DataFrame(alerts)),("paired",pd.DataFrame(pairs)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("train","score","evaluate"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--arm",choices=("local","hierarchy"));p.add_argument("--seed",type=int)
    for n in ("frozen","models","prior","seqmodels"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":train(a.root,a.output,a.arm)
    elif a.mode=="score":score(a.root,a.seed,a.frozen,a.models,a.prior,a.seqmodels,a.output)
    else:evaluate(a.root,a.prior,a.output)
if __name__=="__main__":main()
