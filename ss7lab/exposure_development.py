"""v0.18: label-side exposure audit and negative weighting ablation.
No exposure input is available to an operational detector.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from . import detectors as D
from . import temporal_development as T
from . import normalized_development as N
from . import tail_development as V
from . import episode_development as E
from . import sequential_development as S
from . import joint_development as J
from . import hybrid_development as H
from . import stage_development as Q

TRAIN=tuple(range(48001,48009))
CAL=tuple(range(48101,48109))
TEST=tuple(range(48201,48209))
assert len(set(TRAIN+CAL+TEST))==24
assert not set(TRAIN+CAL+TEST)&set(Q.TRAIN+Q.CAL+Q.TEST+J.CAL+J.TEST+N.TRAIN+N.CAL+N.TEST)
ARMS=("base","downweight","hard")
HEADS=N.HEADS
CANDIDATES=("joint_frozen","base","downweight","hard")
RAW_CAL=12.
NOTICE_CAL=1.5

def columns(d):
    c=[x for x in N.cols(d,"compromise_behavior") if "_context_" not in x and not x.endswith(("_z10","_z60"))]
    assert c and not any(x.startswith(("local_","tap_","exposure","stage_")) for x in c)
    assert not set(c)&set(N.META)
    return c

def exposure(root,seed,d):
    a=pd.read_pickle(root/f"world-{seed}"/"exposure.pkl")
    assert not a.duplicated(["nid","t"]).any()
    x=d[["nid","t"]].merge(a,on=["nid","t"],how="left",validate="one_to_one")
    assert x[["nid","t"]].equals(d[["nid","t"]].reset_index(drop=True))
    assert x.exposed_messages.notna().all()
    # Include short carryover of directly observed scenario-associated traffic.
    g=D.groups(d).to_numpy()
    return x.exposed_messages.groupby(g,sort=False).transform(lambda s:s.rolling(5,min_periods=1).sum()).to_numpy()>0

def weights(q,z,ex,arm):
    w=np.ones(len(q),float)
    count=q.loc[z,"episode"].value_counts()
    w[z]=1/q.loc[z,"episode"].map(count).to_numpy()
    spill=(~z)&q.episode.lt(0).to_numpy()&ex
    factor={"base":1.,"downweight":.10,"hard":3.}[arm]
    w[spill]*=factor
    w[z]/=w[z].sum();w[~z]/=w[~z].sum()
    return w

def fit(root,out,arm):
    xx=[];yy=[];ww=[];cols=None;records=[]
    for s in TRAIN:
        d=N.load(root,s);c=columns(d)
        if cols is None:cols=c
        assert c==cols
        ex=exposure(root,s,d)
        y=T.truth(d,"compromise_behavior").astype(bool);ok=T.usable(d,"compromise_behavior")
        pos=np.flatnonzero(y&ok);neg=np.flatnonzero(~y&ok)
        normal=neg[d.episode.to_numpy()[neg]<0];other=neg[d.episode.to_numpy()[neg]>=0]
        # Fixed identical stratified sampling in all three arms. Draw up to
        # 4000 exposed and 8000 clean negative windows per training world.
        rng=np.random.default_rng(s)
        a,b=normal[ex[normal]],normal[~ex[normal]]
        ix=np.sort(np.r_[pos,other,rng.choice(a,min(4000,len(a)),replace=False),
                        rng.choice(b,min(8000,len(b)),replace=False)])
        q=d.iloc[ix];z=y[ix];w=weights(q,z,ex[ix],arm)
        records.append(dict(seed=s,normal=len(normal),exposed=len(a),
            sample_exposed=int((ex[ix]&~z&q.episode.lt(0).to_numpy()).sum()),positive=int(z.sum()),sample=len(ix)))
        xx.append(q[c].to_numpy(np.float32));yy.append(z.astype(int));ww.append(w)
        print("SAMPLE",arm,records[-1],flush=True);del d,q
    x=np.concatenate(xx);y=np.concatenate(yy);w=np.concatenate(ww);w*=len(w)/w.sum();del xx,yy,ww
    x[~np.isfinite(x)]=np.nan
    m=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,min_samples_leaf=40,
        l2_regularization=9,learning_rate=.07,early_stopping=False,random_state=48000)
    m.fit(x,y,sample_weight=w)
    joblib.dump((cols,m),out/(arm+".joblib"),compress=2)
    (out/"features.json").write_text(json.dumps(dict(arm=arm,train=TRAIN,features=cols),indent=2))
    pd.DataFrame(records).to_csv(out/"training_exposure.csv",index=False)
    print("FIT",arm,len(x),len(cols),flush=True)

def score(root,seed,frozen,models,prior,exposuremodels,out):
    V.save_scores(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed);q=N.load(root,seed);assert q[N.META].equals(d)
    for arm in ARMS:
        a=T.predict(q,joblib.load(exposuremodels/arm/(arm+".joblib")))
        # Own current report required in both arms. Neighbor gaps remain
        # explicit missing values and coverage in the edge model.
        a[~(q.kie_received.eq(1)&q.kie_age.eq(0)).to_numpy()]=0.
        p["exposure:"+arm]=a
    # Separate diagnostic file; never included in the score map or selection.
    np.save(out/"exposure.npy",exposure(root,seed,q),allow_pickle=False)
    np.savez_compressed(out/"scores.npz",**p)
    print("EXPOSURE_SCORED",seed,len(d),flush=True)

def variants(p):
    old={h:p["frozen:"+h] for h in HEADS}
    return {"normalized_frozen":old,"v11_frozen":old,"v14_frozen":old,
        "joint_frozen":old,"base":dict(old,compromise_behavior=p["exposure:base"]),
        "downweight":dict(old,compromise_behavior=p["exposure:downweight"]),
        "hard":dict(old,compromise_behavior=p["exposure:hard"]),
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
    rows=[];eps=[];alerts=[];diag=[];trans=[];exposure_audit=[]
    for seed in TEST:
        d,p=V.read(root,seed);vv=variants(p);vv["selected"]=vv[selected]
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        ex=np.load(root/f"score-{seed}"/"exposure.npy",allow_pickle=False)
        assert len(ex)==len(d) and ex.dtype==bool
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for n,c in cuts.items():
            pp=vv[n]
            m,e,a=T.measure(d,pp,c,n,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a);diag.extend(E.diagnostics(d,pp,c,e,n,seed))
            raw,false=D.budget_counts(d,pp,c)
            normal=d.episode.lt(0).to_numpy()
            exposure_audit.append(dict(seed=seed,model=n,normal=int(normal.sum()),normal_exposed=int((normal&ex).sum()),
                raw=len(raw),raw_exposed=int(ex[raw].sum()),false_notices=len(false),
                false_exposed=sum(bool(ex[max(0,i-D.PERSIST+1):i+1].any()) for i,h in false)))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    ad=pd.DataFrame(exposure_audit);ad.to_csv(out/"exposure_audit.csv",index=False)
    print("EXPOSURE_AUDIT\n",ad.groupby("model")[["normal","normal_exposed","raw","raw_exposed","false_notices","false_exposed"]].sum().to_string(),flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps);dg=pd.DataFrame(diag)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    why=dg[(dg.attack=="compromise")&(dg["mode"]=="truthful")].groupby(["model","reason"]).size().unstack(fill_value=0).reset_index()
    pairs=[H.paired(e,"downweight","base"),H.paired(e,"hard","base")]+[H.paired(e,"selected",b) for b in ("local_recal","joint_frozen","v14_frozen")]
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
    for n in ("frozen","models","prior","prior11","prior14","exposuremodels"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":fit(a.root,a.output,a.arm)
    elif a.mode=="score":score(a.root,a.seed,a.frozen,a.models,a.prior,a.exposuremodels,a.output)
    else:evaluate(a.root,a.prior,a.prior11,a.prior14,a.output)
if __name__=="__main__":main()
