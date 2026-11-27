"""v0.6: load-normalized temporal specialists on unchanged v0.5 worlds."""
import argparse,json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from . import detectors as D
from . import temporal_development as T
from . import context_development as C
from .network import OPS
from .hybrid_development import paired,smooth

TRAIN=C.TRAIN+(36001,36002,36003,36004)
CAL=(36101,36102,36103,36104)
TEST=(36201,36202,36203,36204)
assert not set(TRAIN+CAL+TEST)&set(C.CAL+C.TEST+D.TRAIN+D.CAL+D.TEST+T.TEST)
assert len(set(TRAIN+CAL+TEST))==len(TRAIN+CAL+TEST)
NEW=("sms_interception","irsf","compromise_behavior","local_extended")
HEADS=C.HEADS
META=["nid","t","episode","attack","role","mode","severity","seed"]
# Current-report time series; anchors exclude the entire recent window.
WINDOWS=(5,20,45)
ANCHOR=120

def augment(d,prefix):
    g=D.groups(d);out={}
    fresh=(d.kie_received.eq(1)&d.kie_age.eq(0)) if prefix=="reported_" else pd.Series(True,index=d.index)
    for direction in ("in","out"):
        cols=[prefix+direction+"_"+op for op in OPS]
        count=np.expm1(d[cols].astype(float)).where(fresh,axis=0)
        # Compare service mixture with total workload, not absolute counts only.
        total=count.sum(axis=1,min_count=len(cols))
        for w in WINDOWS:
            sums=count.groupby(g,sort=False).transform(lambda s:s.rolling(w,min_periods=max(3,w//2)).sum())
            denom=sums.sum(axis=1,min_count=len(cols))
            ref=count.groupby(g,sort=False).shift(w).groupby(g,sort=False).transform(lambda s:s.rolling(ANCHOR,min_periods=30).sum())
            refden=ref.sum(axis=1,min_count=len(cols))
            # Jeffreys-style smoothing prevents singularities at rare services.
            share=(sums+.5).div(denom+.5*len(cols),axis=0)
            refshare=(ref+.5).div(refden+.5*len(cols),axis=0)
            for op,c in zip(OPS,cols):
                stem="norm_"+prefix+direction+"_"+op+"_"+str(w)
                out[stem+"_share"]=share[c].to_numpy(np.float32)
                out[stem+"_logratio"]=np.log(share[c]/refshare[c]).clip(-8,8).to_numpy(np.float32)
                # Variance-stabilized count change relative to own workload.
                expected=denom*refshare[c]
                out[stem+"_residual"]=((sums[c]-expected)/np.sqrt(expected+1)).clip(-40,40).to_numpy(np.float32)
            out["norm_"+prefix+direction+"_entropy"+str(w)]=(-(share*np.log(share)).sum(axis=1,min_count=len(cols))).to_numpy(np.float32)
        # Cross-node current relative activity; no future windows or labels.
        # Only the hierarchy can compare remote KIE. Local arm never does so.
        if prefix=="reported_":
            for op,c in zip(OPS,cols):
                x=np.log1p(count[c]);s=x.groupby([d.t,d.role],sort=False)
                # Leave-one-out mean, requiring at least two other fresh nodes.
                n=s.transform("count")-x.notna().astype(int)
                mean=(s.transform("sum")-x)/n.where(n>=2)
                out["norm_"+prefix+direction+"_"+op+"_peerdelta"]=(x-mean).to_numpy(np.float32)
    # Within-node context concentration and endpoint diversity, independent of
    # raw offered load. These fields already traversed the KIE in v0.5.
    context=[c for c in d if c.startswith(prefix+"context_") and
             not ("_mean" in c or "_z" in c) and c.endswith(("_pairs","_sources","_destinations","_top_share","_entropy"))]
    for c in context:
        x=d[c].where(fresh)
        for w in (5,20):
            cur=T.rolling(x,g,w)
            past=x.groupby(g,sort=False).shift(w)
            mu=T.rolling(past,g,ANCHOR,min_periods=30)
            sd=T.rolling(past,g,ANCHOR,"std",30)
            out["norm_"+c+"_mean"+str(w)]=cur.to_numpy(np.float32)
            out["norm_"+c+"_delta"+str(w)]=((cur-mu)/(sd+.05*np.maximum(mu.abs(),.1))).clip(-40,40).to_numpy(np.float32)
    return pd.concat([d,pd.DataFrame(out,index=d.index)],axis=1)

def load(root,seed,local=False):
    d=C.load(root,seed)
    return augment(d,"local_" if local else "reported_")

def cols(d,h):
    if h=="local_extended":
        c=[x for x in d if x.startswith(("local_","norm_local_","role_"))]
    else:
        c=[x for x in d if x.startswith(("reported_","norm_reported_","role_"))]
        if h!="compromise_behavior":c += [x for x in d if x.startswith(("peer_","kie_","zone_"))]
        if h in ("sms_interception","irsf"):
            # Prespecified service-specific normalized features, plus total
            # workload and cross-service baseline. Avoid unrelated context noise.
            op="sms" if h=="sms_interception" else "intl_voice"
            c=[x for x in c if ("_context_" not in x and not x.startswith("norm_")) or
               ("_"+op+"_" in x or x.endswith("_"+op) or "entropy" in x and "_context_" not in x)]
    c=list(dict.fromkeys(c))
    assert c and not any(x.startswith("tap_") for x in c)
    assert not set(c)&set(META+["profile","uid","hard"])
    if h=="local_extended":assert not any("peerdelta" in x or x.startswith(("reported_","peer_","kie_","zone_")) for x in c)
    else:assert not any(x.startswith(("local_","norm_local_")) for x in c)
    return c

def fit(q,h,c,pilot=False):
    if h=="compromise_behavior":q=q.loc[T.usable(q,h)]
    y=(q.episode.to_numpy()>=0).astype(int) if h=="local_extended" else T.truth(q,h)
    pos=y==1;assert pos.any() and (~pos).any()
    w=np.ones(len(q),float);count=q.loc[pos,"uid"].value_counts()
    w[pos]=1/q.loc[pos,"uid"].map(count).to_numpy()
    if "hard" in q:w[(~pos)&q.hard.to_numpy(bool)]*=2.5
    for k in (0,1):w[y==k]*=len(y)/(2*w[y==k].sum())
    x=q[c].to_numpy(np.float32,copy=True);x[~np.isfinite(x)]=np.nan
    model=HistGradientBoostingClassifier(max_iter=45 if pilot else 90,max_leaf_nodes=15,min_samples_leaf=40,
        l2_regularization=8,learning_rate=.07,early_stopping=False,random_state=36000)
    model.fit(x,y,sample_weight=w);return c,model

def sample(d,h,seed,model=None):
    pos=np.flatnonzero(d.episode.to_numpy()>=0);neg=np.flatnonzero(d.episode.to_numpy()<0)
    ix=np.r_[pos,np.random.default_rng(seed).choice(neg,min(8500,len(neg)),replace=False)]
    hard=np.empty(0,int)
    if model is not None:
        p=T.predict(d,model);hard=neg[np.argsort(-p[neg],kind="stable")[:1500]]
    q=d.iloc[np.union1d(ix,hard)][list(dict.fromkeys(cols(d,h)+["episode","attack","mode","seed"]))].copy()
    q["uid"]=q.seed.astype(str)+":"+q.episode.astype(str);q["hard"]=np.isin(q.index,hard)
    return q

def train(root,out,h):
    local=h=="local_extended";base=[]
    for seed in TRAIN:
        d=load(root,seed,local);base.append(sample(d,h,seed));del d
    c=[x for x in base[0] if x not in ("episode","attack","mode","seed","uid","hard")]
    # Split by worlds and use only cross-fold predictions for hard negatives.
    # Both folds contain old/new training networks.
    fold0=(0,1,4,5);fold1=(2,3,6,7)
    pilots=[fit(pd.concat([base[i] for i in fold],ignore_index=True),h,c,True) for fold in (fold0,fold1)]
    del base
    mined=[]
    for i,seed in enumerate(TRAIN):
        d=load(root,seed,local);q=sample(d,h,seed,pilots[1 if i in fold0 else 0]);mined.append(q);del d
        print("MINED",h,seed,int(q.hard.sum()),len(q),flush=True)
    full=pd.concat(mined,ignore_index=True);del mined
    m=fit(full,h,c);joblib.dump(m,out/(h+".joblib"),compress=2)
    (out/"features.json").write_text(json.dumps(dict(head=h,train=TRAIN,features=c),indent=2))
    print("FIT",h,len(full),len(c),flush=True)

def score_all(root,seed,frozen,new):
    d=load(root,seed);a=D.score(d,frozen["context"]);b={h:T.predict(d,new[h]) for h in NEW if h!="local_extended"}
    improved=dict(a,**b)
    # Only the three heads are replaced, integrity and DoS remain frozen.
    out={"local_rf":D.score(d,frozen["local"]),"base_frozen":D.score(d,frozen["base"]),
         "context_frozen":a,"normalized":improved}
    for w in (3,7):
        out["normalized"+str(w)]=dict(improved,compromise_behavior=smooth(d,b["compromise_behavior"],w))
    meta=d[META].copy();del d
    l=load(root,seed,True);assert l[META].equals(meta)
    out["local_extended"]={"all":T.predict(l,new["local_extended"])};del l
    return meta,out

def cal_choose(frames,ps):
    names=("normalized","normalized3","normalized7");logs=[];best=None;cuts={}
    for n in names:
        ss=[p[n] for p in ps]
        c,records=C.choose(frames,ss);cuts[n]=c
        # The exact chosen candidate and score are recovered from measured cal.
        e=pd.DataFrame([x for d,p in zip(frames,ss) for x in T.measure(d,p,c,n,int(d.seed.iloc[0]))[1]])
        by=e.groupby("attack").detected.mean();v=(float(e.detected.mean()),float(by.mean()),float(by.min()))
        logs.append(dict(model=n,recall=v[0],macro=v[1],worst=v[2],allocations=records))
        if best is None or v>best[0]:best=(v,n)
    return best[1],cuts,logs

def evaluate(root,models,frozen_path,prior,out):
    frozen={n:joblib.load(frozen_path/n/(n+".joblib")) for n in ("local","base","context")}
    new={h:joblib.load(models/h/(h+".joblib")) for h in NEW}
    old=json.loads((prior/"selection.json").read_text())["cuts"]
    cuts={"local_rf":old["local"],"base_frozen":old["base"],"context_frozen":old["context"]}
    cal=[];ps=[]
    for s in CAL:
        d,p=score_all(root,s,frozen,new);cal.append(d);ps.append(p)
    chosen,c,logs=cal_choose(cal,ps)
    cuts["normalized"]=c["normalized"];cuts["selected"]=c[chosen]
    cuts["local_extended"]=D.calibrate(cal,[p["local_extended"] for p in ps])
    (out/"selection.json").write_text(json.dumps(dict(train=TRAIN,cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs),indent=2))
    calrows=[]
    for d,p in zip(cal,ps):
        p["selected"]=p[chosen]
        for n in cuts:
            m,_,_=T.measure(d,p[n],cuts[n],n,int(d.seed.iloc[0]));calrows.append(m)
            if n in ("normalized","selected","local_extended"):assert m["budget_ok"]
    pd.DataFrame(calrows).to_csv(out/"calibration.csv",index=False);del cal,ps
    print("SELECTED",chosen,flush=True)
    rows=[];eps=[];alerts=[];trans=[]
    for s in TEST:
        d,p=score_all(root,s,frozen,new);p["selected"]=p[chosen]
        tr=json.loads((root/f"world-{s}"/"transport.json").read_text());trans.append(tr)
        for n in cuts:
            m,e,a=T.measure(d,p[n],cuts[n],n,s);m["profile"]=tr["profile"]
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
    pairs=[paired(e,"selected",b) for b in ("local_rf","local_extended","context_frozen","normalized")]
    prev=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        prev=max(prev,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=prev
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),("compromise",comp),
                ("compromise_detail",detail),("alerts",pd.DataFrame(alerts)),("paired",pd.DataFrame(pairs)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("train","evaluate"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--head",choices=NEW)
    for n in ("models","frozen","prior"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":train(a.root,a.output,a.head)
    else:evaluate(a.root,a.models,a.frozen,a.prior,a.output)
if __name__=="__main__":main()
