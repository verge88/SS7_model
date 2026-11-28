"""v0.9: controlled ablation of extended temporal endpoint-pair KIE."""
import argparse,json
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
from . import sequential_development as S
from . import hybrid_development as H

TRAIN=tuple(range(39001,39009))
CAL=tuple(range(39101,39105))
TEST=tuple(range(39201,39209))
assert len(set(TRAIN+CAL+TEST))==20
assert not set(TRAIN+CAL+TEST)&set(N.TRAIN+N.CAL+N.TEST+V.CAL+V.TEST+S.CAL+S.TEST+C.CAL+C.TEST)
ARMS=("base","history","local_history")
CANDIDATES=("base_replace","history_replace","history_add")
HEADS=C.HEADS

def features(d,arm):
    prefix=("local_","norm_local_","role_") if arm=="local_history" else ("reported_","norm_reported_","role_")
    c=[x for x in d if x.startswith(prefix)]
    if arm=="base":c=[x for x in c if "_history_" not in x]
    else:assert any("_history_" in x for x in c)
    assert c and not any(x.startswith(("tap_","peer_","kie_","zone_")) for x in c)
    assert not set(c)&set(N.META)
    return c

def fit(root,out,arm):
    X=[];Y=[];W=[];cols=None
    for s in TRAIN:
        d=N.load(root,s,arm=="local_history");c=features(d,arm)
        if cols is None:cols=c
        assert c==cols
        y=T.truth(d,"compromise_behavior").astype(bool);ok=T.usable(d,"compromise_behavior")
        pos=np.flatnonzero(y&ok);neg=np.flatnonzero(~y&ok)
        normal=neg[d.episode.to_numpy()[neg]<0]
        other=neg[d.episode.to_numpy()[neg]>=0]
        # Exactly the same rows for the two feature ablation arms.
        ix=np.sort(np.r_[pos,other,np.random.default_rng(s).choice(normal,min(12000,len(normal)),replace=False)])
        yy=y[ix];q=d.iloc[ix];w=np.ones(len(ix))
        counts=q.loc[yy,"episode"].value_counts()
        w[yy]=1/q.loc[yy,"episode"].map(counts).to_numpy()
        w[yy]/=w[yy].sum();w[~yy]/=w[~yy].sum()
        X.append(q[c].to_numpy(np.float32));Y.append(yy.astype(int));W.append(w)
        print("SAMPLE",arm,s,len(ix),int(yy.sum()),flush=True)
        del d,q
    x=np.concatenate(X);y=np.concatenate(Y);w=np.concatenate(W);w*=len(w)/w.sum();del X,Y,W
    x[~np.isfinite(x)]=np.nan
    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,
        l2_regularization=9,learning_rate=.065,early_stopping=False,random_state=39000)
    model.fit(x,y,sample_weight=w);joblib.dump((cols,model),out/(arm+".joblib"),compress=2)
    (out/"features.json").write_text(json.dumps(dict(arm=arm,train=TRAIN,features=cols),indent=2))
    print("FIT",arm,len(x),len(cols),flush=True)

def score(root,seed,frozen,models,prior,seqmodels,historymodels,out):
    S.score(root,seed,frozen,models,prior,seqmodels,out)
    d,p=V.read(out.parent,seed)
    for arm in ARMS:
        q=N.load(root,seed,arm=="local_history");assert q[N.META].equals(d)
        m=joblib.load(historymodels/arm/(arm+".joblib"))
        x=T.predict(q,m)
        if arm!="local_history":x[~(q.kie_received.eq(1)&q.kie_age.eq(0)).to_numpy()]=0.
        p["history:"+arm]=x;del q
    np.savez_compressed(out/"scores.npz",**p)
    print("HISTORY_SCORED",seed,len(d),flush=True)

def variants(p,selected8):
    old={h:p["frozen:"+h] for h in HEADS}
    new={h:p["new:"+h] for h in HEADS}
    return {"normalized_frozen":old,"sequential_frozen":S.variants(p)[selected8],
        "local_frozen":{"all":p["local"]},
        "local_history":{"all":p["local"],"compromise_behavior":p["history:local_history"]},
        "base_replace":dict(new,compromise_behavior=p["history:base"]),
        "history_replace":dict(new,compromise_behavior=p["history:history"]),
        "history_add":dict(new,compromise_sequence=p["history:history"])}

def choose(frames,ps,name):
    # Identical candidate allocations for base/history replace; local control
    # uses two heads and the exact same operational constraints.
    return S.choose(frames,ps,name) if name!="local_history" else local_choose(frames,ps)

def local_choose(frames,ps):
    best=None;log=[]
    for b in (.25,.5,.75):
        c=D.calibrate(frames,ps,(1-b,b));r=S.result(frames,ps,c,"local_history")
        assert r["feasible"];log.append(dict(weight=b,cuts=c,**r))
        if best is None or S.objective(r)>best[0]:best=(S.objective(r),c,r)
    return best[1],best[2],log

def evaluate(root,prior6,prior8,out):
    p6=json.loads((prior6/"selection.json").read_text())
    p8=json.loads((prior8/"selection.json").read_text())
    selected8=p8["selected"]
    cuts={"normalized_frozen":p6["cuts"]["selected"],"sequential_frozen":p8["cuts"]["selected"],
        "local_frozen":p6["cuts"]["local_extended"]}
    cal=[V.read(root,s) for s in CAL];frames=[d for d,p in cal];ps=[variants(p,selected8) for d,p in cal];del cal
    logs={};results={}
    for n in CANDIDATES+("local_history",):
        cuts[n],results[n],logs[n]=choose(frames,[p[n] for p in ps],n)
        print("CAL_VARIANT",n,results[n],flush=True)
    chosen=max(CANDIDATES,key=lambda n:S.objective(results[n]));cuts["selected"]=cuts[chosen]
    for p in ps:p["selected"]=p[chosen]
    calrows=[dict(model=n,**S.result(frames,[p[n] for p in ps],c,n)) for n,c in cuts.items()]
    assert all(x["feasible"] for x in calrows if not x["model"].endswith("_frozen"))
    pd.DataFrame(calrows).to_csv(out/"calibration.csv",index=False)
    (out/"selection.json").write_text(json.dumps(dict(train=TRAIN,cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs),indent=2))
    print("SELECTED",chosen,results[chosen],flush=True);del frames,ps
    rows=[];eps=[];alerts=[];trans=[]
    for s in TEST:
        d,p=V.read(root,s);p=variants(p,selected8);p["selected"]=p[chosen]
        tr=json.loads((root/f"score-{s}"/"transport.json").read_text());trans.append(tr)
        for n,c in cuts.items():
            m,e,a=S.measure(d,p[n],c,n,s);m["profile"]=tr["profile"]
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
    severity=e[(e.attack=="compromise")&(e["mode"]=="truthful")].groupby(["model","severity"]).detected.agg(["count","sum","mean"]).reset_index()
    pairs=[H.paired(e,"history_replace","base_replace")]+[H.paired(e,"selected",b) for b in ("local_history","local_frozen","normalized_frozen","sequential_frozen")]
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    # Paired transport overhead, same seeds and workload profiles but link
    # delivery and random errors may differ with changed KIE serialization.
    transport=[]
    for s in (39201,39203):
        a=trans.loc[trans.seed==s].iloc[0].to_dict()
        b=json.loads((root/f"plain-{s}"/"transport.json").read_text())
        for label,x in (("extended",a),("plain",b)):
            transport.append(dict(seed=s,format=label,profile=x["profile"],kie_wire_bytes=x["kie_wire_bytes"],
                max_kie_util=x["max_kie_util"],max_total_util=x["max_total_util"],kie_delivery=x["received"]/x["polls"]))
    overhead=pd.DataFrame(transport)
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),("compromise",comp),
                ("compromise_detail",detail),("truthful_severity",severity),("alerts",pd.DataFrame(alerts)),
                ("paired",pd.DataFrame(pairs)),("transport",trans),("transport_ablation",overhead)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nTRUTHFUL_SEVERITY\n",severity.to_string(index=False),
          "\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),"\nTRANSPORT_ABLATION\n",overhead.to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("train","score","evaluate"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--arm",choices=ARMS);p.add_argument("--seed",type=int)
    for n in ("frozen","models","prior6","prior8","seqmodels","historymodels"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":fit(a.root,a.output,a.arm)
    elif a.mode=="score":score(a.root,a.seed,a.frozen,a.models,a.prior6,a.seqmodels,a.historymodels,a.output)
    else:evaluate(a.root,a.prior6,a.prior8,a.output)
if __name__=="__main__":main()
