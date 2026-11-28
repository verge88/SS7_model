"""v0.21: target localization by pairwise ranking on training-only exposure.

Same KIE and traffic. Episode-level successful-hop audit is a separate
sidecar; never a model feature, never a calibration criterion.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from . import detectors as D
from . import temporal_development as T
from . import normalized_development as N
from . import tail_development as V
from . import episode_development as E
from . import sequential_development as S
from . import joint_development as J
from . import hybrid_development as H
from . import contrast_development as C
from . import rolecut_development as R

TRAIN=tuple(range(51001,51009))
CAL=tuple(range(51101,51109))
TEST=tuple(range(51201,51209))
assert len(set(TRAIN+CAL+TEST))==24
assert not set(TRAIN+CAL+TEST)&set(R.CAL+R.TEST+N.TRAIN+N.CAL+N.TEST)
ARMS=("point","rank")
CANDIDATES=("joint_frozen","point","rank")
HEADS=N.HEADS
ROLES=V.ROLES
RAW_CAL=12.
NOTICE_CAL=1.5

def columns(d):
    c=C.columns(d)+[x for x in d if x.startswith("role_")]
    assert len(set(c))==len(c) and not set(c)&set(N.META)
    assert not any(x.startswith(("local_","tap_","exposure","audit")) for x in c)
    return c

def pair_rows(d,a):
    # Join only audit-side data, not feature columns. Row positions refer
    # to the same sorted prepared observations. Exclude other attack targets.
    assert not a.duplicated(["episode","nid","t"]).any()
    ref=d[["nid","t","episode","role"]].copy()
    ref["ix"]=np.arange(len(d));ref["fresh"]=C.fresh(d)
    pos=ref.loc[T.truth(d,"compromise_behavior").astype(bool)].copy()
    target=pos.merge(a,on=["episode","nid","t"],how="left",validate="one_to_one")
    target=target.rename(columns={"nid":"target_nid","ix":"target_ix","role":"target_role","fresh":"target_fresh","messages":"target_messages"})
    delivered=target.target_messages.fillna(0)>0
    q=target.loc[delivered&target.target_fresh].merge(
        a.rename(columns={"nid":"other_nid","messages":"other_messages"}),on=["episode","t"],how="inner",validate="one_to_many")
    other=ref.rename(columns={"nid":"other_nid","ix":"other_ix","role":"other_role","fresh":"other_fresh","episode":"other_episode"})
    q=q.merge(other,on=["other_nid","t"],how="inner",validate="many_to_one")
    q=q.loc[q.other_nid.ne(q.target_nid)&q.other_episode.lt(0)&q.other_fresh&q.other_messages.gt(0)].copy()
    q["same_role"]=q.target_role.eq(q.other_role)
    target["delivered"]=delivered
    target["fresh_delivered"]=delivered&target.target_fresh
    target["paired"]=target.target_ix.isin(q.target_ix)
    target["same"]=target.target_ix.isin(q.loc[q.same_role,"target_ix"])
    cov=target.groupby(["episode","target_role"],sort=True).agg(target_windows=("target_ix","size"),
        delivered_windows=("delivered","sum"),fresh_windows=("fresh_delivered","sum"),
        paired_windows=("paired","sum"),same_role_windows=("same","sum")).reset_index().rename(columns={"target_role":"role"})
    return q[["episode","t","target_ix","other_ix","target_role","other_role","same_role","target_messages","other_messages"]].reset_index(drop=True),cov

def read_pairs(root,seed,d):
    a=pd.read_pickle(root/f"world-{seed}"/"episode_exposure.pkl")
    return pair_rows(d,a)

def choose_pairs(q):
    # One deterministic negative per target/epoch. Prefer the same role;
    # if none exists, use a different exposed role. Selection is TRAIN only.
    return q.sort_values(["target_ix","same_role","other_messages","other_ix"],
        ascending=[True,False,False,True]).drop_duplicates("target_ix")

def sample(root,seed):
    d=N.load(root,seed);c=columns(d)
    q,cov=read_pairs(root,seed,d);q=choose_pairs(q)
    y=T.truth(d,"compromise_behavior").astype(bool);fresh=C.fresh(d)
    ok=T.usable(d,"compromise_behavior")&fresh
    pos=np.flatnonzero(y&ok);neg=np.flatnonzero(~y&ok)
    normal=neg[d.episode.to_numpy()[neg]<0];other=neg[d.episode.to_numpy()[neg]>=0]
    pairneg=np.unique(q.other_ix.to_numpy(int))
    rng=np.random.default_rng(seed)
    ordinary=rng.choice(normal,min(6500,len(normal)),replace=False)
    ix=np.unique(np.r_[pos,other,ordinary,pairneg]);v=d.iloc[ix]
    yy=y[ix];rr=v.role.to_numpy();w=np.zeros(len(ix),float)
    count=v.loc[yy,"episode"].value_counts()
    w[yy]=1/v.loc[yy,"episode"].map(count).to_numpy();w[yy]*=.5/w[yy].sum()
    matched=np.isin(ix,pairneg)&~yy;rest=~yy&~matched
    if matched.any() and rest.any():
        w[matched]=.25/matched.sum();w[rest]=.25/rest.sum()
    else:w[~yy]=.5/(~yy).sum()
    i=np.searchsorted(ix,q.target_ix.to_numpy(int));j=np.searchsorted(ix,q.other_ix.to_numpy(int))
    assert np.array_equal(ix[i],q.target_ix) and np.array_equal(ix[j],q.other_ix)
    assert yy[i].all() and (~yy[j]).all()
    ids=q.episode
    pw=1/ids.map(ids.value_counts()).to_numpy(float)
    if len(pw):pw/=pw.sum()
    print("PAIR_SAMPLE",seed,len(ix),len(q),int(q.same_role.sum()),flush=True)
    return c,v[c].to_numpy(np.float32),yy,rr,w,i,j,pw,np.isin(ix,ordinary)

def fit(root,out,arm):
    items=[sample(root,s) for s in TRAIN];cols=items[0][0]
    assert all(x[0]==cols for x in items)
    x=np.concatenate([q[1] for q in items]);y=np.concatenate([q[2] for q in items])
    role=np.concatenate([q[3] for q in items]);w=np.concatenate([q[4] for q in items])/len(items)
    ref=np.concatenate([q[8] for q in items]);i=[];j=[];pw=[];offset=0
    for q in items:
        i.append(q[5]+offset);j.append(q[6]+offset);pw.append(q[7]);offset+=len(q[1])
    i=np.concatenate(i);j=np.concatenate(j);pw=np.concatenate(pw);assert len(i)>0
    pw/=pw.sum()
    transforms={};z=np.empty((len(x),3*len(cols)),np.float32)
    for r in ROLES:
        rr=role==r;a=x[rr&ref].astype(float);a[~np.isfinite(a)]=np.nan
        assert len(a)>100
        center=np.nanmedian(a,axis=0);lo,hi=np.nanpercentile(a,[10,90],axis=0)
        center=np.where(np.isfinite(center),center,0.).astype(np.float32)
        scale=np.where(np.isfinite(hi-lo),np.maximum((hi-lo)/2.563,.05),1.).astype(np.float32)
        transforms[r]=(center,scale);z[rr]=C.preprocess(x[rr],center,scale)
    del x,items
    # Preserve role one-hot differences explicitly because role-specific
    # centering makes constant one-hot columns zero.
    rr=np.column_stack([role==r for r in ROLES]).astype(np.float32)
    z=np.column_stack([z,rr,np.ones(len(z),np.float32)])
    n=len(z);diff=z[i]-z[j]
    if arm=="rank":
        z=np.concatenate([z,diff,-diff]);y=np.r_[y,np.ones(len(i),bool),np.zeros(len(i),bool)]
        w=np.r_[.5*w,.25*pw,.25*pw]
    # Identical sum of sample weights and regularization across arms.
    w*=n/w.sum()
    m=LogisticRegression(C=.05,solver="lbfgs",fit_intercept=False,max_iter=400,tol=1e-5)
    m.fit(z,y.astype(int),sample_weight=w)
    order=diff@m.coef_[0]
    print("FIT",arm,n,len(i),"pair_order",float(np.average((order>0)+.5*(order==0),weights=pw)),"iterations",int(m.n_iter_[0]),flush=True)
    joblib.dump((cols,transforms,m),out/(arm+".joblib"),compress=2)
    (out/"features.json").write_text(json.dumps(dict(arm=arm,train=TRAIN,features=cols,roles=ROLES,
        pairs=len(i),iterations=int(m.n_iter_[0]),converged=bool(m.n_iter_[0]<400)),indent=2))

def predict(d,model):
    cols,transforms,m=model;assert cols==columns(d)
    p=np.full(len(d),-1e6,dtype=np.float64)
    role=d.role.to_numpy()
    for r,(center,scale) in transforms.items():
        ix=np.flatnonzero((role==r)&C.fresh(d))
        if not len(ix):continue
        z=C.preprocess(d.iloc[ix][cols].to_numpy(np.float32),center,scale)
        rr=np.column_stack([role[ix]==k for k in ROLES]).astype(np.float32)
        p[ix]=m.decision_function(np.column_stack([z,rr,np.ones(len(ix),np.float32)]))
    assert np.isfinite(p).all()
    return p

def score(root,seed,frozen,models,prior,rankmodels,out):
    V.save_scores(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed);q=N.load(root,seed);assert q[N.META].equals(d)
    for arm in ARMS:p["rank:"+arm]=predict(q,joblib.load(rankmodels/arm/(arm+".joblib")))
    np.savez_compressed(out/"scores.npz",**p)
    # Store evaluation-only audit after inference; CAL ignores it.
    pairs,cov=read_pairs(root,seed,q)
    pairs.to_pickle(out/"pairs.pkl");cov.to_pickle(out/"coverage.pkl")
    print("RANK_SCORED",seed,len(d),len(pairs),flush=True)

def variants(p):
    old={h:p["frozen:"+h] for h in HEADS}
    return {"normalized_frozen":old,"v11_frozen":old,"v14_frozen":old,
        "joint_frozen":old,"point":dict(old,compromise_behavior=p["rank:point"]),
        "rank":dict(old,compromise_behavior=p["rank:rank"]),
        "local_frozen":{"all":p["local"]},"local_recal":{"all":p["local"]}}

def run_cal(root,prior,prior11,prior14,out):
    saved=json.loads((prior/"selection.json").read_text())["cuts"]
    v11=json.loads((prior11/"selection.json").read_text())["cuts"]
    v14=json.loads((prior14/"selection.json").read_text())["cuts"]
    cuts={"normalized_frozen":saved["selected"],"v11_frozen":v11["selected"],
          "v14_frozen":v14["selected"],"local_frozen":saved["local_extended"]}
    cal=[V.read(root,s) for s in CAL];frames=[d for d,p in cal];ps=[variants(p) for d,p in cal];del cal
    J.RAW_CAL,J.NOTICE_CAL=RAW_CAL,NOTICE_CAL
    logs={};results={}
    for n in CANDIDATES:
        ss=[p[n] for p in ps]
        anchors=[cuts[x] for x in ("normalized_frozen","v11_frozen","v14_frozen")]
        if n!="joint_frozen":
            # Other channels share the frozen score scale; the replaced
            # behavior head starts disabled instead of reusing its threshold.
            anchors=[dict(c,compromise_behavior=max(float(np.max(p["compromise_behavior"])) for p in ss)) for c in anchors]
        cuts[n],results[n],logs[n]=J.choose(frames,ss,anchors)
        print("CAL_VARIANT",n,results[n],flush=True)
    cuts["local_recal"],_,logs["local_recal"]=E.choose(frames,[p["local_recal"] for p in ps],"local_recal")
    for n in ("normalized_frozen","v11_frozen","v14_frozen"):
        ss=[p[n] for p in ps];c=cuts[n]
        r=S.result(frames,ss,c,n)
        r["total_raw"]=sum(len(D.budget_counts(d,p,c)[0])/D.duration(d) for d,p in zip(frames,ss))
        if D.feasible(frames,ss,c,RAW_CAL,NOTICE_CAL):results[n]=r
    chosen=max(results,key=lambda n:J.quality(results[n]));cuts["selected"]=cuts[chosen]
    (out/"selection.json").write_text(json.dumps(dict(train=TRAIN,cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs,
        raw_cal=RAW_CAL,notice_cal=NOTICE_CAL),indent=2))
    print("SELECTED",chosen,results[chosen],flush=True)
    return cuts,chosen

def evaluate(root,prior,prior11,prior14,out):
    cuts,selected=run_cal(root,prior,prior11,prior14,out)
    rows=[];eps=[];alerts=[];diag=[];trans=[];ranking=[];coverage=[]
    for seed in TEST:
        d,p=V.read(root,seed);vv=variants(p);vv["selected"]=vv[selected]
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        pair=pd.read_pickle(root/f"score-{seed}"/"pairs.pkl")
        cov=pd.read_pickle(root/f"score-{seed}"/"coverage.pkl");cov["seed"]=seed;coverage.append(cov)
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for n,c in cuts.items():
            pp=vv[n]
            m,e,a=T.measure(d,pp,c,n,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a);diag.extend(E.diagnostics(d,pp,c,e,n,seed))
            if "compromise_behavior" in pp:
                z=pp["compromise_behavior"]
                q=pair.copy()
                q["delta"]=z[q.target_ix.to_numpy(int)]-z[q.other_ix.to_numpy(int)]
                q["win"]=(q.delta>0).astype(float)+.5*(q.delta==0)
                for (eid,role,same),g in q.groupby(["episode","target_role","same_role"]):
                    ranking.append(dict(seed=seed,model=n,episode=int(eid),role=role,same_role=bool(same),
                        pairs=len(g),win=float(g.win.mean()),mean_delta=float(g.delta.mean())))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    ranks=pd.DataFrame(ranking,columns=["seed","model","episode","role","same_role","pairs","win","mean_delta"])
    ranks.to_csv(out/"ranking_by_episode.csv",index=False)
    cov=pd.concat(coverage,ignore_index=True);cov.to_csv(out/"observability.csv",index=False)
    print("OBSERVABILITY\n",cov.groupby("role")[["target_windows","delivered_windows","fresh_windows","paired_windows","same_role_windows"]].sum().to_string(),flush=True)
    print("RANKING\n",ranks.groupby(["model","role","same_role"])[["win","mean_delta"]].mean().to_string(),flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps);dg=pd.DataFrame(diag)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    why=dg[(dg.attack=="compromise")&(dg["mode"]=="truthful")].groupby(["model","reason"]).size().unstack(fill_value=0).reset_index()
    pairs=[H.paired(e,"rank","point"),H.paired(e,"rank","joint_frozen")]+[H.paired(e,"selected",b) for b in ("local_recal","joint_frozen","v14_frozen")]
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),("compromise",comp),
                ("alerts",pd.DataFrame(alerts)),("diagnostics",dg),("truthful_misses",why),
                ("paired",pd.DataFrame(pairs)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nTRUTHFUL_MISSES\n",why.to_string(index=False),
          "\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("train","score","evaluate"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--arm",choices=ARMS);p.add_argument("--seed",type=int)
    for n in ("frozen","models","prior","prior11","prior14","rankmodels"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":fit(a.root,a.output,a.arm)
    elif a.mode=="score":score(a.root,a.seed,a.frozen,a.models,a.prior,a.rankmodels,a.output)
    else:evaluate(a.root,a.prior,a.prior11,a.prior14,a.output)
if __name__=="__main__":main()
