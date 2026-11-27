"""Independent behavior channel on v0.2 reports. No simulator truth as input."""
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from . import detectors as D
from .network import OPS
from .simulator import CLASSES

# Training and calibration from v0.2. The former test worlds are never loaded.
TRAIN=D.TRAIN
CAL=D.CAL
TEST=(33201,33202,33203,33204)
assert len(set(TRAIN+CAL+D.TEST+TEST))==len(TRAIN+CAL+D.TEST+TEST)
ORDINARY=tuple(c for c in CLASSES if c!="compromise")
ANCHOR=120
WINDOWS=(3,10,30)

def rolling(x,g,w,kind="mean",min_periods=None):
    if min_periods is None:min_periods=max(2,w//2)
    return x.groupby(g,sort=False).transform(lambda s:getattr(s.rolling(w,min_periods=min_periods),kind)())

def augment(d):
    # Current and past only, split at node boundaries and missing epochs.
    # Do not silently repeat a stale report as a new independent measurement.
    g=D.groups(d);fresh=d.kie_received.eq(1)&d.kie_age.eq(0);out={}
    names=["reported_log_in","reported_log_out","reported_imbalance","reported_drop"]
    names += ["reported_"+p+"_"+op for op in OPS for p in ("in","out","begin","complete","relay","share_out")]
    for c in names:
        if c not in d:continue
        x=d[c].astype(float).where(fresh)
        for w in WINDOWS:
            mean=rolling(x,g,w)
            past=x.groupby(g,sort=False).shift(w)
            mu=rolling(past,g,ANCHOR,min_periods=30)
            sd=rolling(past,g,ANCHOR,"std",30)
            out["behavior_"+c+"_mean"+str(w)]=mean.to_numpy(np.float32)
            out["behavior_"+c+"_delta"+str(w)]=((mean-mu)/(sd+.05*np.maximum(mu.abs(),.1))).clip(-40,40).to_numpy(np.float32)
    # Observable service mixture and cross-service persistence. No node IDs,
    # seed, mode, attack, severity, episode identifiers, or independent taps.
    for direction in ("in","out"):
        cols=["reported_"+direction+"_"+op for op in OPS]
        counts=np.expm1(d[cols].astype(float)).where(fresh,axis=0)
        for w in (10,30):
            sums=counts.groupby(g,sort=False).transform(lambda s:s.rolling(w,min_periods=w//2).sum())
            total=sums.sum(axis=1,min_count=len(cols));share=sums.div(total.replace(0,np.nan),axis=0)
            ent=-(share*np.log(share.clip(lower=1e-12))).sum(axis=1,min_count=len(cols))
            out[f"behavior_{direction}_entropy{w}"]=ent.to_numpy(np.float32)
            for op,c in zip(OPS,cols):
                out[f"behavior_{direction}_{op}_share{w}"]=share[c].to_numpy(np.float32)
    return pd.concat([d,pd.DataFrame(out,index=d.index)],axis=1)

def load(root,seed):
    return augment(D.load(root,seed))

def columns(d,head):
    # Behavioral specialist cannot learn report discrepancy or tap shortcuts.
    if head=="compromise_behavior":
        c=[x for x in d if x.startswith(("reported_","behavior_","role_"))]
    else:
        c=D.columns(d,"hierarchy_consensus")+[x for x in d if x.startswith("behavior_")]
    assert c and not any(x.startswith(("tap_","local_")) for x in c)
    assert not set(c)&{"seed","nid","t","episode","attack","mode","severity","uid","hard"}
    return list(dict.fromkeys(c))

def truth(d,head):
    # Mode is a training label ONLY. The deployed head evaluates every node.
    if head=="compromise_behavior":
        return ((d.attack=="compromise")&(d["mode"]=="truthful")).to_numpy(int)
    return (d.attack==head).to_numpy(int)

def usable(d,head):
    if head=="compromise_behavior":
        # Neither positive nor negative examples from report-masking episodes.
        return ((d.attack!="compromise")|(d["mode"]=="truthful")).to_numpy()
    return np.ones(len(d),bool)

def fit_head(d,head,pilot=False):
    c=columns(d,head);d=d.loc[usable(d,head)]
    y=truth(d,head);pos=y==1;assert pos.any() and (~pos).any()
    w=np.ones(len(d),float)
    count=d.loc[pos,"uid"].value_counts()
    w[pos]=1/d.loc[pos,"uid"].map(count).to_numpy()
    if "hard" in d:w[(~pos)&d.hard.to_numpy(bool)]*=3.
    for k in (0,1):w[y==k]*=len(y)/(2*w[y==k].sum())
    x=d[c].to_numpy(np.float32,copy=True);x[~np.isfinite(x)]=np.nan
    model=HistGradientBoostingClassifier(max_iter=50 if pilot else 90,max_leaf_nodes=15,
        min_samples_leaf=40,learning_rate=.065,l2_regularization=7,
        early_stopping=False,random_state=33000)
    model.fit(x,y,sample_weight=w)
    return c,model

def predict(d,model):
    c,m=model;x=d[c].to_numpy(np.float32,copy=True);x[~np.isfinite(x)]=np.nan
    p=np.asarray(m.predict_proba(x)[:,1],np.float64);assert np.isfinite(p).all()
    return p

def sample(d,seed,hard=None):
    y=d.episode.to_numpy()>=0;pos=np.flatnonzero(y);neg=np.flatnonzero(~y)
    ix=np.sort(np.r_[pos,np.random.default_rng(seed).choice(neg,min(18000,len(neg)),replace=False)])
    extra=np.empty(0,int)
    if hard is not None:
        p=predict(d,hard)
        s=np.maximum(p,D.confirmation(d,p))
        # Select difficult NORMAL windows using model from other training worlds.
        extra=neg[np.argsort(-s[neg],kind="stable")[:2500]]
    q=d.iloc[np.union1d(ix,extra)].copy()
    q["uid"]=q.seed.astype(str)+":"+q.episode.astype(str)
    q["hard"]=np.isin(q.index,extra)
    return q

def train(root,out):
    base=[]
    for seed in TRAIN:
        d=load(root,seed);base.append(sample(d,seed));del d
    # Out-of-fold mining: no model sees the world on which it selects negatives.
    pilots=[fit_head(pd.concat(base[:2],ignore_index=True),"compromise_behavior",True),
            fit_head(pd.concat(base[2:],ignore_index=True),"compromise_behavior",True)]
    behavior=[]
    for i,seed in enumerate(TRAIN):
        d=load(root,seed);q=sample(d,seed,pilots[1 if i<2 else 0]);behavior.append(q)
        print("MINED",seed,int(q.hard.sum()),len(q),flush=True);del d
    full=pd.concat(base,ignore_index=True);del base
    models={}
    for c in ORDINARY:
        models[c]=fit_head(full,c);print("FIT",c,len(models[c][0]),flush=True)
    del full
    hard=pd.concat(behavior,ignore_index=True);del behavior
    models["compromise_behavior"]=fit_head(hard,"compromise_behavior")
    print("FIT compromise_behavior",len(models["compromise_behavior"][0]),flush=True)
    joblib.dump(models,out/"temporal.joblib",compress=2)
    (out/"manifest.json").write_text(json.dumps(dict(train=TRAIN,cal=CAL,test=TEST,
        anchor=ANCHOR,windows=WINDOWS,features={k:v[0] for k,v in models.items()},
        mining_folds=[TRAIN[:2],TRAIN[2:]]),indent=2))

def variants(d,frozen,new):
    a=D.score(d,frozen["hierarchy_consensus_special"])
    b=predict(d,new["compromise_behavior"])
    return {
        "local_rf":D.score(d,frozen["local_rf"]),
        "consensus_frozen":a,
        "consensus_behavior":dict(a,compromise_behavior=b),
        "temporal_behavior":{**{k:predict(d,new[k]) for k in ORDINARY},
                              "compromise":a["compromise"],"compromise_behavior":b}
    }

def measure(d,p,cuts,name,seed):
    m,e,a=D.measure(d,p,cuts,name,seed)
    # Both compromise heads identify the same attack class. Reconstruct the
    # first confirmed channel without changing the episode detection rule.
    ids=d.episode.to_numpy();hits={}
    for i,h in D.alarms(d,D.margins_for(p,cuts)):
        block=ids[i-D.PERSIST+1:i+1]
        if (block==block[-1]).all() and block[-1]>=0:
            hits.setdefault(int(block[-1]),h)
    for x in e:
        h=hits.get(x["episode"])
        x["head"]=h or ""
        x["typed"]=int(h is not None and ("compromise" if h=="compromise_behavior" else h)==x["attack"])
    return m,e,a

def choose(frames,ss):
    # Prespecified allocations: equal, greater integrity, greater behavior,
    # greater conventional attack budget. Select only on calibration worlds.
    keys=list(ss[0]);candidates=[np.full(len(keys),1/len(keys))]
    for b,f in ((.10,.25),(.25,.10),(.10,.10),(.25,.25)):
        w=np.array([b if k=="compromise_behavior" else f if k=="compromise" else (1-b-f)/4 for k in keys])
        candidates.append(w)
    best=None;records=[]
    for index,w in enumerate(candidates):
        cut=D.calibrate(frames,ss,w);assert D.feasible(frames,ss,cut)
        ep=pd.DataFrame([x for d,p in zip(frames,ss) for x in measure(d,p,cut,"cal",int(d.seed.iloc[0]))[1]])
        macro=ep.groupby("attack").detected.mean().mean()
        truthful=ep[(ep.attack=="compromise")&(ep["mode"]=="truthful")].detected.mean()
        value=(float(ep.detected.mean()),float(macro),float(truthful),-index)
        records.append(dict(index=index,allocation=dict(zip(keys,map(float,w))),cuts=cut,recall=value[0],macro=value[1],truthful=value[2]))
        if best is None or value>best[0]:best=(value,cut,index)
    print("SELECTED_ALLOCATION",best[2],best[0],flush=True)
    return best[1],records

def evaluate(root,frozen_path,new_path,prior,out):
    frozen=joblib.load(frozen_path/"models.joblib");new=joblib.load(new_path/"temporal.joblib")
    saved=json.loads((prior/"thresholds.json").read_text())
    cal=[load(root,s) for s in CAL];ps=[variants(d,frozen,new) for d in cal]
    cuts={"local_rf":saved["local_rf"],"consensus_frozen":saved["hierarchy_consensus_special_allocated"]}
    cuts["consensus_equal"]=saved["hierarchy_consensus_special"]
    search={}
    for n in ("consensus_behavior","temporal_behavior"):
        cuts[n],search[n]=choose(cal,[p[n] for p in ps])
    (out/"thresholds.json").write_text(json.dumps(cuts,indent=2))
    (out/"allocation_search.json").write_text(json.dumps(search,indent=2))
    calrows=[]
    for d,p in zip(cal,ps):
        p["consensus_equal"]=p["consensus_frozen"]
        for n in cuts:
            assert D.feasible([d],[p[n]],cuts[n]),(n,int(d.seed.iloc[0]))
            calrows.append(measure(d,p[n],cuts[n],n,int(d.seed.iloc[0]))[0])
    pd.DataFrame(calrows).to_csv(out/"calibration.csv",index=False);del cal,ps
    rows=[];eps=[];alerts=[]
    for seed in TEST:
        d=load(root,seed);p=variants(d,frozen,new);p["consensus_equal"]=p["consensus_frozen"]
        for n in cuts:
            m,e,a=measure(d,p[n],cuts[n],n,seed);rows.append(m);eps.extend(e);alerts.extend(a)
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
        del d,p
    m=pd.DataFrame(rows);e=pd.DataFrame(eps)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    detail=e[e.attack=="compromise"].groupby(["model","role","mode","severity"]).detected.agg(["count","sum","mean"]).reset_index()
    trans=pd.DataFrame([json.loads((root/f"world-{s}"/"transport.json").read_text()) for s in TEST])
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),("compromise",comp),("compromise_detail",detail),("alerts",pd.DataFrame(alerts)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nTRANSPORT\n",trans.to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("train","evaluate"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--frozen",type=Path);p.add_argument("--models",type=Path);p.add_argument("--prior",type=Path)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":train(a.root,a.output)
    else:evaluate(a.root,a.frozen,a.models,a.prior,a.output)
if __name__=="__main__":main()
