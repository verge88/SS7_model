"""v0.29: SP-specialized IRSF recovery on fresh CAL/TEST worlds.

v0.28 solved the compromise observability bottleneck; IRSF became the only
attack family below 0.90 TEST recall. This experiment leaves the successful
processor-telemetry compromise head unchanged and replaces only the IRSF score
on SP nodes. Training reuses the untouched 580xx TRAIN worlds, while selection
and final evaluation use fresh 591xx CAL / 592xx TEST worlds.

No tap, local hidden state, scenario IDs, severity, labels, or future values are
used at inference. The candidate family is fixed before the new TEST worlds are
evaluated.
"""
import argparse,json,shutil
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import detectors as D
from . import temporal_development as T
from . import normalized_development as N
from . import tail_development as V
from . import sequential_development as S
from . import joint_development as J
from . import rolecut_development as R
from . import processor_telemetry_development as P
from . import hybrid_development as H

TRAIN=P.TRAIN
CAL=tuple(range(59101,59109))
TEST=tuple(range(59201,59209))
assert len(set(TRAIN+CAL+TEST))==24
assert not set(CAL+TEST)&set(P.CAL+P.TEST+N.TRAIN+N.CAL+N.TEST)
HEADS=N.HEADS
IRSF="irsf"
BEHAVIOR="compromise_behavior"
ARMS=("service","context","temporal")
CANDIDATES=("proc",)+ARMS
SPLIT=(BEHAVIOR,)
RAW_CAL=P.RAW_CAL
NOTICE_CAL=P.NOTICE_CAL
META=set(N.META+["profile","uid","hard"])
FORBIDDEN=("local_","tap_","audit","exposure")

def load(root,seed):
    return P.load(root,seed)

def columns(d,arm):
    service=N.cols(d,IRSF)
    context=[x for x in d if x.startswith(
        ("reported_","norm_reported_","peer_","kie_","zone_","role_"))]
    # The normalized v0.6 head intentionally excluded flow-context features.
    # v0.29 tests them explicitly while keeping the IRSF service prior.
    context=list(dict.fromkeys(service+context))
    if arm=="service":
        c=service
    elif arm=="context":
        c=context
    else:
        causal=[x for x in d if x.startswith(("behavior_","processor_")) and
                ("intl_voice" in x or "voice" in x or "entropy" in x or
                 x.startswith("processor_"))]
        c=list(dict.fromkeys(context+causal))
    assert c and not set(c)&META
    assert not any(x.startswith(FORBIDDEN) for x in c)
    return c

def sample(d,seed,arm,hard_model):
    c=columns(d,arm)
    sp=d.role.eq("SP").to_numpy()
    y=T.truth(d,IRSF).astype(bool)
    assert np.all(~y|sp)
    hard_score=T.predict(d,hard_model)
    normal=np.flatnonzero(sp&~y&d.episode.lt(0).to_numpy())
    other=np.flatnonzero(sp&~y&d.episode.ge(0).to_numpy())
    pos=np.flatnonzero(y)
    assert len(pos) and len(normal)
    rng=np.random.default_rng(np.random.SeedSequence([seed,290]))
    random=rng.choice(normal,min(9000,len(normal)),replace=False)
    hard=normal[np.argsort(-hard_score[normal],kind="stable")[:2000]]
    ix=np.unique(np.r_[pos,other,random,hard])
    q=d.iloc[ix];z=y[ix]
    w=np.ones(len(ix),float)
    count=q.loc[z,"episode"].value_counts()
    w[z]=1/q.loc[z,"episode"].map(count).to_numpy()
    w[(~z)&np.isin(ix,hard)]*=3.
    w[z]*=.5/w[z].sum();w[~z]*=.5/w[~z].sum()
    x=q[c].to_numpy(np.float32,copy=True);x[~np.isfinite(x)]=np.nan
    print("SAMPLE",arm,seed,len(ix),int(z.sum()),len(hard),len(c),flush=True)
    return c,x,z,w

def fit(root,out,arm,hard_path):
    hard=joblib.load(hard_path/(IRSF+".joblib"))
    chunks=[];cols=None
    for seed in TRAIN:
        d=load(root,seed);c,x,y,w=sample(d,seed,arm,hard)
        if cols is None:cols=c
        assert c==cols
        chunks.append((x,y,w));del d
    x=np.concatenate([q[0] for q in chunks])
    y=np.concatenate([q[1] for q in chunks])
    w=np.concatenate([q[2] for q in chunks]);w*=len(w)/w.sum()
    finite=np.isfinite(x);count=finite.sum(axis=0)
    lo=np.full(x.shape[1],np.nan);hi=np.full(x.shape[1],np.nan)
    valid=count>0
    if valid.any():
        lo[valid]=np.nanmin(x[:,valid],axis=0);hi[valid]=np.nanmax(x[:,valid],axis=0)
    keep=(count>=2)&(lo<hi)
    kept=[c for c,k in zip(cols,keep) if k]
    assert kept;x=x[:,keep]
    model=HistGradientBoostingClassifier(
        max_iter=100,max_leaf_nodes=19,min_samples_leaf=35,
        l2_regularization=9,learning_rate=.06,
        early_stopping=False,random_state=59290)
    model.fit(x,y.astype(int),sample_weight=w)
    joblib.dump((kept,model),out/(arm+".joblib"),compress=2)
    (out/"features.json").write_text(json.dumps(dict(
        arm=arm,train=TRAIN,features=kept,dropped=len(cols)-len(kept),
        estimator=dict(max_iter=100,max_leaf_nodes=19,min_samples_leaf=35,
                       l2_regularization=9,learning_rate=.06)),indent=2))
    print("FIT",arm,len(x),int(y.sum()),len(kept),len(cols)-len(kept),flush=True)

def sp_replace(d,old,model):
    out=np.asarray(old,float).copy()
    ix=np.flatnonzero(d.role.eq("SP").to_numpy())
    q=d.iloc[ix];p=T.predict(q,model)
    fresh=q.kie_received.eq(1).to_numpy()&q.kie_age.eq(0).to_numpy()
    p[~fresh]=0.;out[ix]=p
    return out

def score(root,seed,frozen,models,prior,proc,irsfmodels,out):
    V.save_scores(root,seed,frozen,models,prior,out)
    meta,p=V.read(out.parent,seed)
    d=load(root,seed);assert d[N.META].equals(meta)
    raw=np.asarray(p["frozen:"+BEHAVIOR],float)
    proc_models=joblib.load(proc/"proc.joblib")
    p["irsf29:proc_behavior"]=P.replace_roles(d,raw,proc_models)
    old=np.asarray(p["frozen:"+IRSF],float)
    for arm in ARMS:
        m=joblib.load(irsfmodels/("irsf29-"+arm)/(arm+".joblib"))
        p["irsf29:"+arm]=sp_replace(d,old,m)
    np.savez_compressed(out/"scores.npz",**p)
    print("IRSF29_SCORED",seed,len(d),flush=True)

def variants(p):
    raw={h:np.asarray(p["frozen:"+h],np.float64) for h in HEADS}
    base=dict(raw,compromise_behavior=np.asarray(p["irsf29:proc_behavior"],float))
    out={"proc":base}
    for arm in ARMS:
        q=dict(base);q[IRSF]=np.asarray(p["irsf29:"+arm],float);out[arm]=q
    return out

def quality(r):
    # v0.28 already passed 0.90 total recall; v0.29 explicitly minimizes the
    # weak-class bottleneck up to 0.90 before optimizing total performance.
    return (min(r["worst"],.90),r["recall"],r["macro"],r["truthful"],
            -r["worst_raw"],-r["worst_notice"],-r["total_raw"])

def disabled_irsf_anchor(ps,base_cut):
    c=dict(base_cut)
    c[IRSF]=max(float(np.max(p[IRSF])) for p in ps)
    return c

def run_cal(root,prior28,out):
    prior=json.loads((prior28/"selection.json").read_text())
    cal=[V.read(root,s) for s in CAL]
    frames=[d for d,p in cal];vv=[variants(p) for d,p in cal];del cal
    J.RAW_CAL,J.NOTICE_CAL=RAW_CAL,NOTICE_CAL
    results={};cuts={};logs={}
    base_raw=[v["proc"] for v in vv]
    base=[R.expand(d,p,SPLIT) for d,p in zip(frames,base_raw)]
    cuts["proc"],results["proc"],logs["proc"]=J.choose(
        frames,base,[prior["cuts"]["selected"]])
    collapsed=[];zero=None
    for d,p in zip(frames,base_raw):
        R.exact_equivalence(d,p,cuts["proc"],SPLIT)
        q,zero=R.collapse(d,p,cuts["proc"],SPLIT);collapsed.append(q)
    assert D.feasible(frames,collapsed,zero,RAW_CAL,NOTICE_CAL)
    print("CAL_VARIANT","proc",results["proc"],flush=True)
    for arm in ARMS:
        raw=[v[arm] for v in vv]
        ps=[R.expand(d,p,SPLIT) for d,p in zip(frames,raw)]
        anchor=disabled_irsf_anchor(ps,cuts["proc"])
        c,r,log=J.choose(frames,ps,[anchor])
        cuts[arm],results[arm],logs[arm]=c,r,log
        collapsed=[];zero=None
        for d,p in zip(frames,raw):
            R.exact_equivalence(d,p,c,SPLIT)
            q,zero=R.collapse(d,p,c,SPLIT);collapsed.append(q)
        exact=S.result(frames,collapsed,zero,arm)
        assert D.feasible(frames,collapsed,zero,RAW_CAL,NOTICE_CAL)
        for k in ("recall","macro","worst","truthful","worst_raw","worst_notice"):
            assert np.isclose(exact[k],r[k]),(arm,k,exact[k],r[k])
        print("CAL_VARIANT",arm,r,flush=True)
    chosen=max(CANDIDATES,key=lambda n:quality(results[n]))
    cuts["selected"]=cuts[chosen]
    (out/"selection.json").write_text(json.dumps(dict(
        train=TRAIN,cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs,
        raw_cal=RAW_CAL,notice_cal=NOTICE_CAL,weak_class_floor=.90,
        candidates=CANDIDATES),indent=2))
    pd.DataFrame([dict(model=n,**r) for n,r in results.items()]).to_csv(
        out/"calibration.csv",index=False)
    print("SELECTED",chosen,results[chosen],flush=True)
    return cuts,chosen

def evaluate(root,prior28,out):
    cuts,selected=run_cal(root,prior28,out)
    rows=[];eps=[];alerts=[];trans=[]
    for seed in TEST:
        d,p=V.read(root,seed);vv=variants(p)
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        assert tr.get("processing_telemetry") is True
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for name,c in cuts.items():
            model=selected if name=="selected" else name
            raw=vv[model]
            R.exact_equivalence(d,raw,c,SPLIT)
            pp,cc=R.collapse(d,raw,c,SPLIT)
            m,e,a=T.measure(d,pp,cc,name,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a)
            print("TEST",seed,name,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps)
    summary=m.groupby("model").agg(
        worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
        recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),
        worst_raw=("raw_day","max"),notice_day=("notice_day","mean"),
        worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(
        episodes=("episode","count"),detected=("detected","sum"),
        recall=("detected","mean"),typed_recall=("typed","mean"),
        delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(
        macro_recall="mean",worst_class="min").reset_index(),on="model")
    pairs=[H.paired(e,"selected","proc")]
    if selected!="service":pairs.append(H.paired(e,"selected","service"))
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),
                ("by_attack",by),("alerts",pd.DataFrame(alerts)),
                ("paired",pd.DataFrame(pairs)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),
          "\nBY ATTACK\n",by.to_string(index=False),
          "\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("train","score","evaluate"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int)
    p.add_argument("--arm",choices=ARMS)
    for n in ("hard","frozen","models","prior","proc","irsfmodels","prior28"):
        p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":fit(a.root,a.output,a.arm,a.hard)
    elif a.mode=="score":
        score(a.root,a.seed,a.frozen,a.models,a.prior,a.proc,a.irsfmodels,a.output)
    else:evaluate(a.root,a.prior28,a.output)

if __name__=="__main__":main()
