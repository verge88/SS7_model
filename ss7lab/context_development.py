"""v0.5: flow context ablation under varied offered signaling load."""
import argparse,json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from . import detectors as D
from . import temporal_development as T
from .simulator import CLASSES
TRAIN=(35001,35002,35003,35004)
CAL=(35101,35102,35103,35104)
TEST=(35201,35202,35203,35204)
HEADS=tuple(CLASSES)+("compromise_behavior",)
assert not set(TRAIN+CAL+TEST)&set(D.TRAIN+D.CAL+D.TEST+T.TEST)
# Exact same observed worlds for both feature arms. No tap data.
def load(root,seed):
    d=D.load(root,seed)
    g=D.groups(d);fresh=d.kie_received.eq(1)&d.kie_age.eq(0);out={}
    names=[c for c in d if c.startswith("reported_context_")]
    for c in names:
        x=d[c].where(fresh)
        for w in (5,20):
            out[c+"_mean"+str(w)]=T.rolling(x,g,w).to_numpy(np.float32)
    return pd.concat([d,pd.DataFrame(out,index=d.index)],axis=1)

def columns(d,arm,h):
    if arm=="local":c=D.columns(d,"local")
    elif h=="compromise_behavior":
        c=[x for x in d if x.startswith(("reported_","role_"))]
    else:c=D.columns(d,"hierarchy_consensus")
    if arm=="base":c=[x for x in c if "_context_" not in x]
    if arm=="local":c=[x for x in c if "_context_" not in x]
    assert c and not any(x.startswith("tap_") for x in c)
    assert not set(c)&{"seed","nid","t","episode","attack","mode","severity","profile","traffic_scale","uid"}
    return c

def fit(d,arm,h):
    c=columns(d,arm,h);q=d.loc[T.usable(d,h)] if h=="compromise_behavior" else d
    y=(q.episode.to_numpy()>=0).astype(int) if h=="all" else T.truth(q,h)
    pos=y==1;assert pos.any() and (~pos).any()
    w=np.ones(len(q),float);count=q.loc[pos,"uid"].value_counts()
    w[pos]=1/q.loc[pos,"uid"].map(count).to_numpy()
    for k in (0,1):w[y==k]*=len(y)/(2*w[y==k].sum())
    x=q[c].to_numpy(np.float32,copy=True);x[~np.isfinite(x)]=np.nan
    if arm=="local":
        m=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),
            RandomForestClassifier(n_estimators=60,min_samples_leaf=15,max_depth=14,n_jobs=2,random_state=35000))
        m.fit(x,y,randomforestclassifier__sample_weight=w)
    else:
        m=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,min_samples_leaf=40,
            learning_rate=.075,l2_regularization=7,early_stopping=False,random_state=35000)
        m.fit(x,y,sample_weight=w)
    return c,m

def train(root,out,arm):
    rows=[]
    for seed in TRAIN:
        d=load(root,seed)
        pos=np.flatnonzero(d.episode.to_numpy()>=0);neg=np.flatnonzero(d.episode.to_numpy()<0)
        ix=np.sort(np.r_[pos,np.random.default_rng(seed).choice(neg,min(14000,len(neg)),replace=False)])
        q=d.iloc[ix].copy();q["uid"]=q.seed.astype(str)+":"+q.episode.astype(str)
        # Drop columns unused by every head in this arm before concatenation.
        keep=set(["uid","episode","attack","mode"])
        for h in HEADS if arm!="local" else ("all",):keep.update(columns(q,arm,h))
        rows.append(q[[c for c in q if c in keep]]);del d,q
    d=pd.concat(rows,ignore_index=True);models={}
    for h in HEADS if arm!="local" else ("all",):
        models[h]=fit(d,arm,h);print("FIT",arm,h,len(models[h][0]),flush=True)
    joblib.dump(models,out/(arm+".joblib"),compress=2)
    (out/"features.json").write_text(json.dumps({h:v[0] for h,v in models.items()},indent=2))

def measure(d,p,cuts,name,seed):
    return T.measure(d,p,cuts,name,seed)

def choose(frames,ss):
    keys=list(ss[0]);alloc=[np.full(len(keys),1/len(keys))]
    if len(keys)==6:
        for b,f in ((.1,.2),(.25,.1),(.4,.1)):
            alloc.append(np.array([b if k=="compromise_behavior" else f if k=="compromise" else (1-b-f)/4 for k in keys]))
    best=None;records=[]
    for i,w in enumerate(alloc):
        cuts=D.calibrate(frames,ss,w);assert D.feasible(frames,ss,cuts)
        e=pd.DataFrame([x for d,p in zip(frames,ss) for x in measure(d,p,cuts,"cal",int(d.seed.iloc[0]))[1]])
        by=e.groupby("attack").detected.mean()
        value=(float(e.detected.mean()),float(by.mean()),float(by.min()),-i)
        records.append(dict(index=i,weights=dict(zip(keys,map(float,w))),cuts=cuts,recall=value[0],macro=value[1],worst=value[2]))
        if best is None or value>best[0]:best=(value,cuts,i)
    return best[1],records

def evaluate(root,models,out):
    names=("local","base","context")
    models={n:joblib.load(models/n/(n+".joblib")) for n in names}
    cal=[];ps=[]
    for seed in CAL:
        d=load(root,seed);ps.append({n:D.score(d,h) for n,h in models.items()})
        cal.append(d[["nid","t","episode","attack","role","mode","severity","seed"]].copy());del d
    cuts={};search={}
    for n in names:cuts[n],search[n]=choose(cal,[p[n] for p in ps])
    (out/"selection.json").write_text(json.dumps(dict(train=TRAIN,cal=CAL,test=TEST,cuts=cuts,search=search),indent=2))
    del cal,ps
    rows=[];eps=[];alerts=[];trans=[]
    for seed in TEST:
        d=load(root,seed);m=json.loads((root/f"world-{seed}"/"transport.json").read_text());trans.append(m)
        for n,h in models.items():
            q,e,a=measure(d,D.score(d,h),cuts[n],n,seed);q["profile"]=m["profile"]
            for x in e:x["profile"]=m["profile"]
            rows.append(q);eps.extend(e);alerts.extend(a)
            print("TEST",seed,n,q["recall"],q["raw_day"],q["notice_day"],flush=True)
        del d
    m=pd.DataFrame(rows);e=pd.DataFrame(eps)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    detail=e[e.attack=="compromise"].groupby(["model","role","mode","severity"]).detected.agg(["count","sum","mean"]).reset_index()
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),("compromise",comp),
                ("compromise_detail",detail),("alerts",pd.DataFrame(alerts)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nTRANSPORT\n",trans.to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("train","evaluate"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--arm",choices=("local","base","context"));p.add_argument("--models",type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":train(a.root,a.output,a.arm)
    else:evaluate(a.root,a.models,a.output)
if __name__=="__main__":main()
