"""Independent calibration, causal features and channel confirmation."""
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier,IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,average_precision_score
from .simulator import CLASSES
TRAIN=(32001,32002,32003,32004)
CAL=(32101,32102,32103,32104)
TEST=(32201,32202,32203,32204)
RAW=20.;NOTICE=2.;WARM=40;PERSIST=3;COOLDOWN=20
MODELS=("local_rf","hierarchy_special","hierarchy_consensus_special","hierarchy_tap_special")
def groups(d):
    return (d.nid.ne(d.nid.shift())|d.t.ne(d.t.shift()+1)).cumsum()
def prepare(d):
    d=d.sort_values(["nid","t"]).reset_index(drop=True).copy();g=groups(d);f={}
    for c in [c for c in d if c.startswith(("local_","reported_","peer_","tap_")) and ("log_" in c or "_location" in c or "_voice" in c or "_sms" in c or c.startswith(("peer_weighted_","peer_signed_","peer_strength_","tap_weighted_","tap_signed_")))]:
        x=d[c]
        for w in (10,60):
            m=x.groupby(g).transform(lambda s:s.shift(1).rolling(w,min_periods=5).mean())
            sd=x.groupby(g).transform(lambda s:s.shift(1).rolling(w,min_periods=5).std())
            f[c+"_z"+str(w)]=((x-m)/(sd+.05*np.maximum(m.abs(),.1))).clip(-40,40)
    for role in ("SP","STP","SCP","IGW"):f["role_"+role]=(d.role==role).astype(float)
    return pd.concat([d,pd.DataFrame(f)],axis=1).loc[d.t>=WARM].reset_index(drop=True)
def columns(d,arm):
    prefix=("local_","role_") if arm=="local" else ("reported_","peer_","kie_","zone_","role_")
    if arm=="hierarchy_tap":prefix+=("tap_",)
    c=[x for x in d if x.startswith(prefix)]
    if arm=="hierarchy":c=[x for x in c if not x.startswith(tuple("peer_"+k+"_" for k in ("weighted","signed","strength","positive_fraction","negative_fraction","median","edges","volume")))]
    assert c and not set(c)&{"seed","t","nid","episode","attack","mode","severity"}
    return c
def load(root,seed):return prepare(pd.read_pickle(root/f"world-{seed}"/"observed.pkl"))
def fit(root,out):
    d=[]
    for seed in TRAIN:
        q=load(root,seed);q["uid"]=q.seed.astype(str)+":"+q.episode.astype(str)
        pos=np.flatnonzero(q.episode.to_numpy()>=0);neg=np.flatnonzero(q.episode.to_numpy()<0)
        ix=np.sort(np.r_[pos,np.random.default_rng(seed).choice(neg,min(18000,len(neg)),replace=False)])
        d.append(q.iloc[ix])
    d=pd.concat(d,ignore_index=True);models={}
    for name in MODELS:
        arm="local" if name.startswith("local") else "hierarchy_tap" if "_tap_" in name else "hierarchy_consensus" if "_consensus_" in name else "hierarchy"
        c=columns(d,arm);x=d[c].to_numpy(dtype=np.float32);models[name]={}
        for h in CLASSES if name.endswith("_special") else ("all",):
            y=(d.attack!="normal").to_numpy(int) if h=="all" else (d.attack==h).to_numpy(int)
            if name.endswith("_if"):
                est=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),IsolationForest(n_estimators=80,random_state=42,n_jobs=2))
                est.fit(x[y==0])
            else:
                w=np.ones(len(d));p=y==1;counts=d.loc[p,"uid"].value_counts()
                w[p]=1/d.loc[p,"uid"].map(counts).to_numpy()
                for k in (0,1):w[y==k]*=len(y)/(2*w[y==k].sum())
                est=(RandomForestClassifier(n_estimators=80,min_samples_leaf=15,max_depth=14,n_jobs=2,random_state=42)
                     if name.endswith("_rf") else HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=5,learning_rate=.07,early_stopping=False,random_state=42))
                est=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),est)
                est.fit(x,y,**{est.steps[-1][0]+"__sample_weight":w})
            models[name][h]=(c,est);print("FIT",name,h,len(c),flush=True)
    joblib.dump(models,out/"models.joblib",compress=2)
    (out/"features.json").write_text(json.dumps({n:{h:x[0] for h,x in v.items()} for n,v in models.items()},indent=2))
def score(d,heads):
    out={}
    for h,(c,m) in heads.items():
        x=d[c].to_numpy(dtype=np.float32)
        out[h]=m.predict_proba(x)[:,1] if hasattr(m,"predict_proba") else -m.decision_function(x)
        out[h]=np.asarray(out[h],dtype=np.float64)
        assert np.isfinite(out[h]).all()
    return out
def confirmation(d,x):
    x=np.asarray(x,dtype=np.float64);z=np.full(len(x),-np.inf)
    if len(x)<PERSIST:return z
    g=groups(d).to_numpy();win=np.lib.stride_tricks.sliding_window_view(x,PERSIST)
    valid=g[PERSIST-1:]==g[:len(g)-PERSIST+1]
    z[PERSIST-1:]=np.where(valid,win.min(axis=1),-np.inf)
    return z
def alarms(d,margin):
    heads=list(margin);m=np.column_stack([confirmation(d,margin[h]) for h in heads]);z=m.max(axis=1)
    out=[];last={}
    for i in np.flatnonzero(z>0):
        n=int(d.nid.iloc[i]);t=int(d.t.iloc[i])
        if t-last.get(n,-100000)>=COOLDOWN:
            out.append((int(i),heads[int(m[i].argmax())]));last[n]=t
    return out
def duration(d):return d.t.nunique()/2880.
def cut(x,budget,days):
    x=np.sort(np.asarray(x)[np.isfinite(x)])
    if len(x)==0:raise ValueError("empty calibration reference")
    n=int(math.floor(budget*days))
    return float(x[max(0,len(x)-n-1)]) if n<len(x) else float(np.nextafter(x[0],-np.inf))
def margins_for(p,cuts):
    return {h:np.asarray(p[h],dtype=np.float64)-float(cuts[h]) for h in p}

def budget_counts(d,p,cuts):
    margin=margins_for(p,cuts);ids=d.episode.to_numpy()
    raw=np.flatnonzero((ids<0)&(np.maximum.reduce(list(margin.values()))>0))
    false=[]
    for i,h in alarms(d,margin):
        block=ids[i-PERSIST+1:i+1]
        if not ((block==block[-1]).all() and block[-1]>=0):
            false.append((i,h))
    return raw,false

def feasible(frames,ss,cuts,raw_budget=RAW,notice_budget=NOTICE):
    for d,p in zip(frames,ss):
        raw,false=budget_counts(d,p,cuts)
        if len(raw)>math.floor(raw_budget*duration(d)+1e-10) or len(false)>math.floor(notice_budget*duration(d)+1e-10):return False
    return True

def calibrate(frames,ss,allocation=None):
    heads=list(ss[0]);k=len(heads)
    weights=np.full(k,1/k) if allocation is None else np.asarray(allocation,float)
    assert len(weights)==k and (weights>0).all() and np.isclose(weights.sum(),1)
    cuts={};days=sum(duration(d) for d in frames)
    for h,weight in zip(heads,weights):
        raw=[];peaks=[]
        for d,p in zip(frames,ss):
            neg=d.episode.to_numpy()<0;x=np.asarray(p[h],dtype=np.float64)
            raw.append(cut(x[neg],RAW*weight,duration(d)))
            z=confirmation(d,np.where(neg,x,-np.inf))
            q=pd.DataFrame({"n":d.nid,"bin":d.t//COOLDOWN,"z":z}).groupby(["n","bin"]).z.max().to_numpy()
            peaks.extend(q[np.isfinite(q)])
        cuts[h]=max(raw+[cut(peaks,NOTICE*weight,days)] if peaks else raw)
    # The exact operational decision is the only feasibility oracle.
    # Recompute after each change, including cooldown and mixed confirmations.
    for step in range(1000):
        offenders=[]
        for d,p in zip(frames,ss):
            raw,false=budget_counts(d,p,cuts)
            if step==0:print("CAL_INITIAL",int(d.seed.iloc[0]) if "seed" in d else -1,len(raw),len(false),cuts,flush=True)
            if len(raw)>math.floor(RAW*duration(d)+1e-10):
                for h in heads:
                    x=np.asarray(p[h],dtype=np.float64)
                    v=x[raw];v=v[v>cuts[h]]
                    if len(v):offenders.append((float(v.min()-cuts[h]),h,float(v.min())))
            if len(false)>math.floor(NOTICE*duration(d)+1e-10):
                for i,h in false:
                    strength=float(np.min(np.asarray(p[h],dtype=np.float64)[i-PERSIST+1:i+1]))
                    offenders.append((strength-cuts[h],h,strength))
        if not offenders:
            assert feasible(frames,ss,cuts)
            print("CAL_FEASIBLE",step,cuts,flush=True)
            return cuts
        _,h,x=min(offenders,key=lambda q:(q[0],q[1]))
        cuts[h]=max(float(np.nextafter(cuts[h],np.inf)),x)
    raise RuntimeError("joint calibration did not converge")

def tune_allocation(frames,ss):
    """Fixed candidate allocations, chosen on calibration only; no test access."""
    heads=list(ss[0]);k=len(heads)
    allocations=[np.full(k,1/k)]
    if k>1:
        for i in range(k):
            for mass in (.35,.50):
                w=np.full(k,(1-mass)/(k-1));w[i]=mass;allocations.append(w)
    best=None;records=[]
    for index,w in enumerate(allocations):
        cuts=calibrate(frames,ss,w);assert feasible(frames,ss,cuts)
        all_eps=[]
        for d,p in zip(frames,ss):
            _,eps,_=measure(d,p,cuts,"candidate",int(d.seed.iloc[0]));all_eps.extend(eps)
        ep=pd.DataFrame(all_eps);by=ep.groupby("attack").detected.mean()
        # Prioritize total detection, then macro recall and worst class.
        value=(float(ep.detected.mean()),float(by.mean()),float(by.min()),-index)
        records.append(dict(index=index,weights=dict(zip(heads,map(float,w))),cuts=cuts,recall=value[0],macro=value[1],worst=value[2]))
        if best is None or value>best[0]:best=(value,cuts,index)
    print("ALLOCATION_SELECTED",best[2],best[0],flush=True)
    return best[1],records
def measure(d,p,cuts,name,seed):
    margin=margins_for(p,cuts);u=np.maximum.reduce(list(margin.values()))
    y=d.episode.to_numpy()>=0;ids=d.episode.to_numpy();hits={};false=0;mixed=0;alarmlist=[]
    for i,h in alarms(d,margin):
        block=ids[i-PERSIST+1:i+1]
        if (block==block[-1]).all() and block[-1]>=0:hits.setdefault(int(block[-1]),(int(d.t.iloc[i]),h))
        elif (block<0).all():false+=1
        else:mixed+=1
        alarmlist.append(dict(seed=seed,model=name,nid=int(d.nid.iloc[i]),t=int(d.t.iloc[i]),head=h))
    eps=[]
    for eid,g in d[d.episode>=0].groupby("episode"):
        hit=hits.get(eid);cls=g.attack.iloc[0]
        eps.append(dict(seed=seed,model=name,episode=int(eid),attack=cls,role=g.role.iloc[0],mode=g["mode"].iloc[0],severity=float(g.severity.iloc[0]),detected=int(hit is not None),typed=int(hit is not None and hit[1]==cls),delay_s=float((hit[0]-g.t.min()+2)*30) if hit else np.nan))
    days=duration(d);raw=int(((u>0)&~y).sum());r=sum(x["detected"] for x in eps)
    exact_raw,exact_false=budget_counts(d,p,cuts)
    assert raw==len(exact_raw) and false+mixed==len(exact_false),"inconsistent operating counters"
    m=dict(seed=seed,model=name,episodes=len(eps),detected=r,recall=r/len(eps),raw_day=raw/days,notice_day=(false+mixed)/days,mixed=mixed,fpr=raw/(~y).sum(),auc=roc_auc_score(y,u),ap=average_precision_score(y,u),budget_ok=int(raw/days<=RAW and (false+mixed)/days<=NOTICE))
    return m,eps,alarmlist
def evaluate(root,models,out):
    model=joblib.load(models/"models.joblib");cal=[load(root,s) for s in CAL]
    thresholds={};allocation_log={};variants={}
    for n,h in model.items():
        scores=[score(d,h) for d in cal]
        thresholds[n]=calibrate(cal,scores);variants[n]=h
        if n=="hierarchy_consensus_special":
            alt=n+"_allocated"
            thresholds[alt],allocation_log[alt]=tune_allocation(cal,scores)
            variants[alt]=h
    model=variants
    (out/"allocation_search.json").write_text(json.dumps(allocation_log,indent=2))
    (out/"thresholds.json").write_text(json.dumps(thresholds,indent=2));print("THRESHOLDS",thresholds,flush=True)
    rows=[];episodes=[];alarmlist=[];calrows=[]
    for seed,d in zip(CAL,cal):
        for n,h in model.items():calrows.append(measure(d,score(d,h),thresholds[n],n,seed)[0])
    pd.DataFrame(calrows).to_csv(out/"calibration.csv",index=False)
    print("CALIBRATION\n",pd.DataFrame(calrows).to_string(index=False),flush=True)
    assert all(x["budget_ok"] for x in calrows),"calibration budget verification failed"
    del cal
    for seed in TEST:
        d=load(root,seed)
        for n,h in model.items():
            m,e,a=measure(d,score(d,h),thresholds[n],n,seed);rows.append(m);episodes.extend(e);alarmlist.extend(a)
    m=pd.DataFrame(rows);e=pd.DataFrame(episodes)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),recall=("recall","mean"),fpr=("fpr","mean"),auc=("auc","mean"),ap=("ap","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    trans=pd.DataFrame([json.loads((root/f"world-{s}"/"transport.json").read_text()) for s in TEST])
    comp=e[e.attack=="compromise"].groupby(["model","role","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    for n,q in (("summary",summary),("by_attack",by),("metrics",m),("calibration",pd.DataFrame(calrows)),("episodes",e),("alarms",pd.DataFrame(alarmlist)),("transport",trans),("compromise",comp)):q.to_csv(out/(n+".csv"),index=False)
    (out/"protocol.json").write_text(json.dumps(dict(train=TRAIN,cal=CAL,test=TEST,raw=RAW,notice=NOTICE,persistence=PERSIST,cooldown=COOLDOWN),indent=2))
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),"\nCOMPROMISE\n",comp.to_string(index=False),"\nTRANSPORT\n",trans.to_string(index=False),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("train","evaluate"));p.add_argument("--root",type=Path,required=True);p.add_argument("--models",type=Path);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":fit(a.root,a.output)
    else:evaluate(a.root,a.models,a.output)
if __name__=="__main__":main()
