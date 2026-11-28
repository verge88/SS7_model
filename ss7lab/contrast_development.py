"""v0.12: matched-background contrastive ranking, role-specific models.

Only training pairs use the counterfactual branch. Inference uses the
observed KIE of one network and static functional role. No audit features.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from . import detectors as D
from . import temporal_development as T
from . import normalized_development as N
from . import tail_development as V
from . import sequential_development as S
from . import episode_development as E
from . import graph_development as G
from . import hybrid_development as H

TRAIN=G.TRAIN
CAL=tuple(range(42101,42109))
TEST=tuple(range(42201,42209))
assert len(set(TRAIN+CAL+TEST))==24
assert not set(CAL+TEST)&set(G.TRAIN+G.CAL+G.TEST+E.TRAIN+E.CAL+E.TEST+N.TRAIN+N.CAL+N.TEST)
ROLES=V.ROLES
ARMS=("point","contrast")
CANDIDATES=("frozen_recal","point","contrast","contrast3")
HEADS=N.HEADS

def columns(d):
    # Compact, predefined observed behavior inputs; no identifiers,
    # absolute time, ground truth, packet labels, or audit counters.
    c=[k for k in d if (
        k.startswith("reported_") and "_context_" not in k and
        not k.endswith(("_z10","_z60")) and
        not k.startswith("reported_history_")
        or k.startswith("norm_reported_") and "_context_" not in k and
        ("_logratio" in k or "_residual" in k or "_peerdelta" in k)
        or k.startswith("graph_") and k.endswith(("_own","_contrast"))
    )]
    assert c and not set(c)&set(N.META)
    assert all(k.startswith(("reported_","norm_reported_","graph_")) for k in c)
    return c

def fresh(d):return (d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy()

def verify_pair(d,q,a,b):
    assert a["background_digest"]==b["background_digest"]
    assert a["adjacency"]==b["adjacency"]
    assert d[["nid","t","role"]].equals(q[["nid","t","role"]])
    assert len(b["suppressed"])==8
    pos=T.truth(d,"compromise_behavior").astype(bool)
    assert (q.loc[pos,"episode"]<0).all()
    assert set(d.loc[pos,"episode"].unique())==set(b["suppressed"])

def sample(root,seed):
    a=G.load(root,seed);b=G.load(root/"control",seed)
    ma=json.loads((root/f"world-{seed}"/"transport.json").read_text())
    mb=json.loads((root/"control"/f"world-{seed}"/"transport.json").read_text())
    verify_pair(a,b,ma,mb);c=columns(a);assert c==columns(b)
    pos=T.truth(a,"compromise_behavior").astype(bool)
    usable=T.usable(a,"compromise_behavior")
    result={}
    for role in ROLES:
        rr=a.role.eq(role).to_numpy()
        ip=np.flatnonzero(pos&rr&fresh(a)&fresh(b))
        ineg=np.flatnonzero(~pos&usable&rr&fresh(a)&a.episode.lt(0).to_numpy())
        other=np.flatnonzero(~pos&usable&rr&fresh(a)&a.episode.ge(0).to_numpy())
        rng=np.random.default_rng(seed)
        normal=rng.choice(ineg,min(3500,len(ineg)),replace=False)
        ix=np.r_[normal,other]
        assert len(ip)>0 and len(normal)>0
        # Both arms have the same positive examples, matched negative
        # windows and sampled ordinary negatives.
        p=a.iloc[ip][c].to_numpy(np.float32)
        q=b.iloc[ip][c].to_numpy(np.float32)
        n=a.iloc[ix][c].to_numpy(np.float32)
        ids=a.iloc[ip].episode
        w=1/ids.map(ids.value_counts()).to_numpy(float)
        w/=w.sum()
        result[role]=(p,q,n,w,len(normal))
        print("PAIR_SAMPLE",seed,role,len(ip),len(ix),flush=True)
    return c,result

def preprocess(x,center,scale):
    z=(np.asarray(x,dtype=np.float32)-center)/scale
    z=np.clip(np.where(np.isfinite(z),z,0.),-8.,8.)
    # Piecewise-linear basis permits distinct high/low-tail behavior.
    return np.concatenate([z,np.maximum(z-1,0),np.maximum(-z-1,0)],axis=1).astype(np.float32)

def design(p,q,n,w,arm):
    """Pointwise logistic loss plus optional symmetric pairwise loss.

    A constant column is 1 for pointwise inputs, 0 for differences,
    so the ranking loss cannot use the intercept as a shortcut.
    """
    assert len(p)==len(q)==len(w)
    x=np.concatenate([p,q,n]);x=np.column_stack([x,np.ones(len(x),np.float32)])
    y=np.r_[np.ones(len(p),int),np.zeros(len(q)+len(n),int)]
    w=w/w.sum()
    # Half of negative weight on exactly matched normal windows.
    weights=np.r_[.5*w,.25*w,np.full(len(n),.25/len(n))]
    if arm=="contrast":
        diff=p-q
        dx=np.column_stack([diff,np.zeros(len(diff),np.float32)])
        x=np.concatenate([x,dx,-dx])
        y=np.r_[y,np.ones(len(diff),int),np.zeros(len(diff),int)]
        weights=np.r_[.5*weights,.25*w,.25*w]
    assert np.isclose(weights.sum(),1)
    weights*=len(weights)
    return x,y,weights

def fit(root,out,arm):
    all_data={r:[] for r in ROLES};cols=None
    for seed in TRAIN:
        c,data=sample(root,seed)
        if cols is None:cols=c
        assert c==cols
        for role in ROLES:all_data[role].append(data[role])
    models={};report=[]
    for role,items in all_data.items():
        p=np.concatenate([x[0] for x in items]);q=np.concatenate([x[1] for x in items])
        n=np.concatenate([x[2] for x in items]);w=np.concatenate([x[3] for x in items])/len(items)
        ref=np.concatenate([x[2][:x[4]] for x in items]).astype(float)
        ref[~np.isfinite(ref)]=np.nan
        # Fitted ONLY on ordinary sampled TRAIN observations of this role.
        center=np.nanmedian(ref,axis=0)
        lo,hi=np.nanpercentile(ref,[10,90],axis=0)
        center=np.where(np.isfinite(center),center,0.).astype(np.float32)
        scale=np.where(np.isfinite(hi-lo),np.maximum((hi-lo)/2.563,.05),1.).astype(np.float32)
        del ref
        p,q,n=[preprocess(x,center,scale) for x in (p,q,n)]
        x,y,ww=design(p,q,n,w,arm)
        m=LogisticRegression(C=.05,solver="lbfgs",fit_intercept=False,max_iter=400,tol=1e-5)
        m.fit(x,y,sample_weight=ww)
        if m.n_iter_[0]>=400:raise RuntimeError("logistic convergence: "+role)
        models[role]=(center,scale,m)
        diff=(p-q)@m.coef_[0,:-1]
        report.append(dict(role=role,positive_rows=len(p),negative_rows=len(q)+len(n),
            paired_order=float(np.average(diff>0,weights=w)),median_delta=float(np.median(diff)),
            iterations=int(m.n_iter_[0])))
        print("FIT",arm,report[-1],flush=True)
        del x,y,ww,p,q,n,w
    joblib.dump((cols,models),out/(arm+".joblib"),compress=2)
    pd.DataFrame(report).to_csv(out/"training_pairs.csv",index=False)
    (out/"features.json").write_text(json.dumps(dict(arm=arm,train=TRAIN,features=cols,roles=ROLES),indent=2))

def predict(d,model):
    cols,models=model
    assert cols==columns(d)
    p=np.full(len(d),-1e6,dtype=np.float64)
    for role,(center,scale,m) in models.items():
        ix=np.flatnonzero(d.role.eq(role).to_numpy()&fresh(d))
        x=preprocess(d.iloc[ix][cols].to_numpy(np.float32),center,scale)
        x=np.column_stack([x,np.ones(len(x),np.float32)])
        if len(x):p[ix]=m.decision_function(x)
    assert np.isfinite(p).all()
    return p

def smooth(d,p):
    # Causal score average. Missing reports reset the sequence, not a
    # large artificial negative that contaminates subsequent windows.
    g=(D.groups(d).ne(D.groups(d).shift())|
       pd.Series(p<=-1e6)|pd.Series(p<=-1e6).shift(fill_value=False)).cumsum()
    z=pd.Series(p).where(p>-1e6).groupby(g).transform(lambda s:s.rolling(3,min_periods=1).mean())
    return z.fillna(-1e6).to_numpy(float)

def score(root,seed,frozen,models,prior,contrastmodels,out):
    V.save_scores(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed)
    q=G.load(root,seed);assert q[N.META].equals(d)
    for arm in ARMS:
        p["contrast:"+arm]=predict(q,joblib.load(contrastmodels/arm/(arm+".joblib")))
    p["contrast:smooth"]=smooth(d,p["contrast:contrast"])
    np.savez_compressed(out/"scores.npz",**p)
    print("CONTRAST_SCORED",seed,len(d),flush=True)

def variants(p):
    old={h:p["frozen:"+h] for h in HEADS}
    return {"normalized_frozen":old,"v11_frozen":old,"frozen_recal":old,
            "local_frozen":{"all":p["local"]},"local_recal":{"all":p["local"]},
            "point":dict(old,compromise_behavior=p["contrast:point"]),
            "contrast":dict(old,compromise_behavior=p["contrast:contrast"]),
            "contrast3":dict(old,compromise_behavior=p["contrast:smooth"])}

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
    (out/"selection.json").write_text(json.dumps(dict(train=TRAIN,cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs),indent=2))
    print("SELECTED",chosen,results[chosen],flush=True);del frames,ps
    rows=[];eps=[];alerts=[];diag=[];trans=[];tails=[]
    for s in TEST:
        d,raw=V.read(root,s);p=variants(raw);p["selected"]=p[chosen]
        tr=json.loads((root/f"score-{s}"/"transport.json").read_text())
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for n,c in cuts.items():
            m,e,a=T.measure(d,p[n],c,n,s);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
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
    pairs=[H.paired(e,"contrast","point")]+[H.paired(e,"selected",b) for b in ("local_recal","v11_frozen","frozen_recal")]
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
    for n in ("frozen","models","prior","prior11","contrastmodels"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":fit(a.root,a.output,a.arm)
    elif a.mode=="score":score(a.root,a.seed,a.frozen,a.models,a.prior,a.contrastmodels,a.output)
    else:evaluate(a.root,a.prior,a.prior11,a.output)
if __name__=="__main__":main()
