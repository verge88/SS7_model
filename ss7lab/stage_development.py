"""v0.17: symbolic transaction-stage measurement ablation."""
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
from . import evidence_development as Q
from .network import OPS,stage_count

TRAIN=tuple(range(47001,47009))
CAL=tuple(range(47101,47109))
TEST=tuple(range(47201,47209))
assert len(set(TRAIN+CAL+TEST))==24
assert not set(TRAIN+CAL+TEST)&set(Q.REF+Q.CAL+Q.TEST+J.CAL+J.TEST+N.TRAIN+N.CAL+N.TEST)
ARMS=("base","stage")
HEADS=N.HEADS
CANDIDATES=("joint_frozen","base","stage")
RAW_CAL=12.
NOTICE_CAL=1.5

def augment(d):
    """Use only received stage counters. Summaries are causal and no
    true transaction identifiers or scenario flags are used."""
    g=D.groups(d);out={}
    fresh=d.kie_received.eq(1)&d.kie_age.eq(0)
    for direction in ("in","out"):
        for op in OPS:
            names=["stage_reported_"+direction+"_"+op+"_"+str(k) for k in range(stage_count(op))]
            count=np.expm1(d[names].astype(float)).where(fresh,axis=0)
            for w in (5,20):
                sums=count.groupby(g,sort=False).transform(lambda s:s.rolling(w,min_periods=max(3,w//2)).sum())
                total=sums.sum(axis=1,min_count=len(names))
                past=count.groupby(g,sort=False).shift(w).groupby(g,sort=False).transform(lambda s:s.rolling(120,min_periods=30).sum())
                pt=past.sum(axis=1,min_count=len(names))
                share=(sums+.5).div(total+.5*len(names),axis=0)
                ref=(past+.5).div(pt+.5*len(names),axis=0)
                for k,c in enumerate(names):
                    key=f"stage_derived_{direction}_{op}_{k}_{w}"
                    out[key+"_share"]=share[c].to_numpy(np.float32)
                    out[key+"_change"]=np.log(share[c]/ref[c]).clip(-8,8).to_numpy(np.float32)
    return pd.concat([d,pd.DataFrame(out,index=d.index)],axis=1)

def columns(d,arm):
    c=N.cols(d,"compromise_behavior")
    # Keep one shared compact behavior representation; only edge arm
    # sees link summaries. Both have identical sampled rows and training.
    c=[x for x in c if "_context_" not in x and not x.endswith(("_z10","_z60"))]
    if arm=="stage":
        c += [x for x in d if x.startswith(("stage_reported_","stage_derived_"))]
    assert c and len(set(c))==len(c)
    assert not set(c)&set(N.META)
    assert not any(x.startswith(("local_","tap_")) for x in c)
    return c

def fit(root,out,arm):
    xx=[];yy=[];ww=[];cols=None
    for s in TRAIN:
        d=augment(N.load(root,s));c=columns(d,arm)
        if cols is None:cols=c
        assert c==cols
        y=T.truth(d,"compromise_behavior").astype(bool);ok=T.usable(d,"compromise_behavior")
        pos=np.flatnonzero(y&ok);neg=np.flatnonzero(~y&ok)
        normal=neg[d.episode.to_numpy()[neg]<0];other=neg[d.episode.to_numpy()[neg]>=0]
        ix=np.sort(np.r_[pos,other,np.random.default_rng(s).choice(normal,min(10000,len(normal)),replace=False)])
        q=d.iloc[ix];z=y[ix];w=np.ones(len(ix))
        count=q.loc[z,"episode"].value_counts()
        w[z]=1/q.loc[z,"episode"].map(count).to_numpy()
        w[z]/=w[z].sum();w[~z]/=w[~z].sum()
        xx.append(q[c].to_numpy(np.float32));yy.append(z.astype(int));ww.append(w)
        print("SAMPLE",arm,s,len(ix),int(z.sum()),flush=True);del d,q
    x=np.concatenate(xx);y=np.concatenate(yy);w=np.concatenate(ww);w*=len(w)/w.sum();del xx,yy,ww
    x[~np.isfinite(x)]=np.nan
    m=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,min_samples_leaf=40,
        l2_regularization=9,learning_rate=.07,early_stopping=False,random_state=47000)
    m.fit(x,y,sample_weight=w)
    joblib.dump((cols,m),out/(arm+".joblib"),compress=2)
    (out/"features.json").write_text(json.dumps(dict(arm=arm,train=TRAIN,features=cols),indent=2))
    print("FIT",arm,len(x),len(cols),flush=True)

def score(root,seed,frozen,models,prior,stagemodels,out):
    V.save_scores(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed);q=augment(N.load(root,seed));assert q[N.META].equals(d)
    for arm in ARMS:
        a=T.predict(q,joblib.load(stagemodels/arm/(arm+".joblib")))
        # Own current report required in both arms. Neighbor gaps remain
        # explicit missing values and coverage in the edge model.
        a[~(q.kie_received.eq(1)&q.kie_age.eq(0)).to_numpy()]=0.
        p["stage:"+arm]=a
    np.savez_compressed(out/"scores.npz",**p)
    print("STAGE_SCORED",seed,len(d),flush=True)

def variants(p):
    old={h:p["frozen:"+h] for h in HEADS}
    return {"normalized_frozen":old,"v11_frozen":old,"v14_frozen":old,
        "joint_frozen":old,"base":dict(old,compromise_behavior=p["stage:base"]),
        "stage":dict(old,compromise_behavior=p["stage:stage"]),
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
    rows=[];eps=[];alerts=[];diag=[];trans=[]
    for seed in TEST:
        d,p=V.read(root,seed);vv=variants(p);vv["selected"]=vv[selected]
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for n,c in cuts.items():
            pp=vv[n]
            m,e,a=T.measure(d,pp,c,n,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a);diag.extend(E.diagnostics(d,pp,c,e,n,seed))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    audit(root,out,cuts)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps);dg=pd.DataFrame(diag)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    why=dg[(dg.attack=="compromise")&(dg["mode"]=="truthful")].groupby(["model","reason"]).size().unstack(fill_value=0).reset_index()
    pairs=[H.paired(e,"stage","base")]+[H.paired(e,"selected",b) for b in ("local_recal","joint_frozen","v14_frozen")]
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

def audit(root,out,cuts):
    """Diagnostic paired workload plan, not an operational input.
    Controls suppress truthful episodes and leave background plan intact.
    Link and holding RNG are not paired; observed outcomes may differ."""
    records=[];transport=[]
    for seed in (TEST[0],TEST[2]):
        d,p=V.read(root,seed);q,z=V.read(root/"control",seed)
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        co=json.loads((root/"control"/f"score-{seed}"/"transport.json").read_text())
        assert tr["background_digest"]==co["background_digest"] and tr["adjacency"]==co["adjacency"]
        assert d[["nid","t","role"]].equals(q[["nid","t","role"]])
        truth=d[(d.attack=="compromise")&d["mode"].eq("truthful")]
        assert q.loc[truth.index,"episode"].lt(0).all()
        for eid,g in truth.groupby("episode"):
            for arm in ARMS:
                x=p["stage:"+arm][g.index];y=z["stage:"+arm][g.index]
                cut=cuts[arm]["compromise_behavior"]
                records.append(dict(seed=seed,episode=int(eid),role=g.role.iloc[0],severity=float(g.severity.iloc[0]),
                    model=arm,mean_delta=float((x-y).mean()),max_delta=float(x.max()-y.max()),
                    case_cross=int(np.any(x>cut)),control_cross=int(np.any(y>cut))))
        plain=json.loads((root/"plain"/f"world-{seed}"/"transport.json").read_text())
        assert tr["background_digest"]==plain["background_digest"]
        for label,t in (("stage",tr),("plain",plain)):
            transport.append(dict(seed=seed,format=label,kie_wire_bytes=t["kie_wire_bytes"],
                max_kie_util=t["max_kie_util"],delivery=t["received"]/t["polls"]))
    pd.DataFrame(records).to_csv(out/"paired_observability.csv",index=False)
    pd.DataFrame(transport).to_csv(out/"stage_transport.csv",index=False)
    print("STAGE_TRANSPORT\n",pd.DataFrame(transport).to_string(index=False),flush=True)
    print("PAIRED_OBSERVABILITY\n",pd.DataFrame(records).groupby(["model","role"])[["mean_delta","max_delta","case_cross","control_cross"]].mean().to_string(),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("train","score","evaluate"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--arm",choices=ARMS);p.add_argument("--seed",type=int)
    for n in ("frozen","models","prior","prior11","prior14","stagemodels"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":fit(a.root,a.output,a.arm)
    elif a.mode=="score":score(a.root,a.seed,a.frozen,a.models,a.prior,a.stagemodels,a.output)
    else:evaluate(a.root,a.prior,a.prior11,a.prior14,a.output)
if __name__=="__main__":main()
