"""v0.10: weak episode supervision with out-of-world witness selection.

Plain v0.5 KIE, same scenarios and simulator. Frozen v0.6 pilot trained
on disjoint worlds. No test tuning, no report metadata as model features.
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
from . import sequential_development as S
from . import history_development as I
from . import hybrid_development as H

TRAIN=tuple(range(40001,40009))
CAL=tuple(range(40101,40109))
TEST=tuple(range(40201,40209))
assert len(set(TRAIN+CAL+TEST))==24
assert not set(TRAIN+CAL+TEST)&set(N.TRAIN+N.CAL+N.TEST+V.CAL+V.TEST+S.CAL+S.TEST+I.TRAIN+I.CAL+I.TEST)
ARMS=("row","mil")
HEADS=N.HEADS
CANDIDATES=("frozen_recal","row","mil","mil3")
RAW_CAL=12.
NOTICE_CAL=1.5

def witnesses(d,p,y,fraction=.4):
    """Select the union of strongest fully positive 3-window blocks.

    Pilot scores are out-of-world predictions. Labels used only for training
    witness selection, never in inference. Equal fraction per episode.
    """
    assert len(d)==len(p)==len(y)
    chosen=np.zeros(len(d),bool);ids=d.episode.to_numpy()
    z=D.confirmation(d,p)
    for eid in np.unique(ids[y]):
        ix=np.flatnonzero(y&(ids==eid))
        ends=ix[ix>=D.PERSIST-1]
        ends=np.asarray([i for i in ends if np.isfinite(z[i]) and
            np.all(y[i-D.PERSIST+1:i+1]) and
            np.all(ids[i-D.PERSIST+1:i+1]==eid)],dtype=int)
        if not len(ends):continue
        n=max(1,int(np.ceil(fraction*len(ends))))
        for i in ends[np.argsort(-z[ends],kind="stable")[:n]]:
            chosen[i-D.PERSIST+1:i+1]=True
    assert np.all(~chosen|y)
    return chosen

def columns(d):
    c=N.cols(d,"compromise_behavior")
    assert not any("_history_" in k or k.startswith(("local_","tap_")) for k in c)
    return c

def fit(root,pilot_path,out,arm):
    pilot=joblib.load(pilot_path/"compromise_behavior.joblib")
    X=[];Y=[];W=[];cols=None;records=[]
    for seed in TRAIN:
        d=N.load(root,seed);c=columns(d)
        if cols is None:cols=c
        assert c==cols
        y=T.truth(d,"compromise_behavior").astype(bool);ok=T.usable(d,"compromise_behavior")
        p=T.predict(d,pilot);witness=witnesses(d,p,y)
        pos=np.flatnonzero(y&ok);neg=np.flatnonzero(~y&ok)
        normal=neg[d.episode.to_numpy()[neg]<0];other=neg[d.episode.to_numpy()[neg]>=0]
        # Same sampled negatives and same row set in both training arms.
        rnd=np.random.default_rng(seed).choice(normal,min(12000,len(normal)),replace=False)
        persistent=D.confirmation(d,p)
        hard=normal[np.argsort(-persistent[normal],kind="stable")[:1800]]
        ix=np.union1d(np.r_[pos,other,rnd],hard)
        q=d.iloc[ix];hit=y[ix];w=np.ones(len(ix))
        w[~hit&np.isin(ix,hard)]*=2.
        if arm=="mil":w[hit&witness[ix]]*=5.
        # Each episode has identical total positive weight in both arms;
        # only within-episode distribution of weights differs.
        per=pd.Series(w[hit],index=q.index[hit]).groupby(q.loc[hit,"episode"]).transform("sum")
        w[hit]/=per.to_numpy()
        w[hit]/=w[hit].sum();w[~hit]/=w[~hit].sum()
        X.append(q[c].to_numpy(np.float32));Y.append(hit.astype(int));W.append(w)
        records.append(dict(seed=seed,positive_rows=int(hit.sum()),witness_rows=int(witness[ix].sum()),
            witness_fraction=float(witness[ix].sum()/hit.sum()),sampled=len(ix),hard=len(hard)))
        print("SAMPLE",arm,records[-1],flush=True);del d,q
    x=np.concatenate(X);y=np.concatenate(Y);w=np.concatenate(W);w*=len(w)/w.sum();del X,Y,W
    x[~np.isfinite(x)]=np.nan
    model=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=40,
        l2_regularization=9,learning_rate=.07,early_stopping=False,random_state=40000)
    model.fit(x,y,sample_weight=w)
    joblib.dump((cols,model),out/(arm+".joblib"),compress=2)
    pd.DataFrame(records).to_csv(out/"training_witnesses.csv",index=False)
    (out/"features.json").write_text(json.dumps(dict(arm=arm,train=TRAIN,pilot_train=N.TRAIN,features=cols),indent=2))
    print("FIT",arm,len(x),len(cols),flush=True)

def score(root,seed,frozen,models,prior,episode_models,out):
    V.save_scores(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed)
    x=N.load(root,seed);assert x[N.META].equals(d)
    for arm in ARMS:
        model=joblib.load(episode_models/arm/(arm+".joblib"))
        a=T.predict(x,model)
        a[~(x.kie_received.eq(1)&x.kie_age.eq(0)).to_numpy()]=0.
        p["episode:"+arm]=a
    np.savez_compressed(out/"scores.npz",**p)
    print("EPISODE_SCORED",seed,len(d),flush=True)

def variants(d,p):
    old={h:p["frozen:"+h] for h in HEADS}
    return {"normalized_frozen":old,"frozen_recal":old,"local_frozen":{"all":p["local"]},
            "local_recal":{"all":p["local"]},
            "row":dict(old,compromise_behavior=p["episode:row"]),
            "mil":dict(old,compromise_behavior=p["episode:mil"]),
            "mil3":dict(old,compromise_behavior=H.smooth(d,p["episode:mil"],3))}

def conservative_calibrate(frames,ps,w):
    # Apply stricter budgets during calibration only. Restore globals before
    # reporting or evaluation; no test dependent threshold correction.
    a,b=D.RAW,D.NOTICE
    try:
        D.RAW,D.NOTICE=RAW_CAL,NOTICE_CAL
        cuts=D.calibrate(frames,ps,w)
    finally:D.RAW,D.NOTICE=a,b
    assert D.feasible(frames,ps,cuts,RAW_CAL,NOTICE_CAL)
    return cuts

def choose(frames,ps,name):
    keys=list(ps[0]);n=len(keys)
    weights=[np.full(n,1/n)]
    if n>1:
        for mass in (.15,.30,.45):
            w=np.full(n,(1-mass)/(n-1));w[keys.index("compromise_behavior")]=mass;weights.append(w)
    best=None;log=[]
    for i,w in enumerate(weights):
        c=conservative_calibrate(frames,ps,w)
        r=S.result(frames,ps,c,name);assert r["feasible"]
        log.append(dict(index=i,cuts=c,weights=dict(zip(keys,map(float,w))),**r))
        if best is None or S.objective(r)>best[0]:best=(S.objective(r),c,r)
    return best[1],best[2],log

def diagnostics(d,p,cuts,episodes,name,seed):
    """Separate score overlap, confirmation loss and cooldown loss.

    Labels only for retrospective analysis. Count an episode as crossed if
    ANY head crosses during it, regardless of type. Confirmation must be
    wholly inside the episode, exactly as operational measurement.
    """
    margin=D.margins_for(p,cuts);u=np.maximum.reduce(list(margin.values()))
    z=np.maximum.reduce([D.confirmation(d,m) for m in margin.values()])
    ids=d.episode.to_numpy();hits={e["episode"]:e for e in episodes};out=[]
    for eid,g in d[d.episode>=0].groupby("episode"):
        ix=g.index.to_numpy();good=ix[ix>=D.PERSIST-1]
        good=np.asarray([i for i in good if np.all(ids[i-D.PERSIST+1:i+1]==eid)],int)
        crossed=bool(np.any(u[ix]>0));confirmed=bool(np.any(z[good]>0))
        e=hits[int(eid)];detected=bool(e["detected"])
        assert not detected or confirmed
        why="detected" if detected else "cooldown" if confirmed else "persistence" if crossed else "below_threshold"
        out.append(dict(seed=seed,model=name,episode=int(eid),attack=e["attack"],role=e["role"],mode=e["mode"],
            severity=e["severity"],crossed=int(crossed),confirmed=int(confirmed),detected=int(detected),reason=why,
            max_margin=float(u[ix].max()),max_confirmed_margin=float(z[good].max()) if len(good) else np.nan))
    return out

def evaluate(root,prior,out):
    saved=json.loads((prior/"selection.json").read_text())["cuts"]
    cuts={"normalized_frozen":saved["selected"],"local_frozen":saved["local_extended"]}
    cal=[V.read(root,s) for s in CAL];frames=[d for d,p in cal];ps=[variants(d,p) for d,p in cal];del cal
    logs={};results={}
    for n in CANDIDATES+("local_recal",):
        cuts[n],results[n],logs[n]=choose(frames,[p[n] for p in ps],n)
        print("CAL_VARIANT",n,results[n],flush=True)
    chosen=max(CANDIDATES,key=lambda n:S.objective(results[n]));cuts["selected"]=cuts[chosen]
    for p in ps:p["selected"]=p[chosen]
    calrows=[dict(model=n,**S.result(frames,[p[n] for p in ps],c,n)) for n,c in cuts.items()]
    pd.DataFrame(calrows).to_csv(out/"calibration.csv",index=False)
    (out/"selection.json").write_text(json.dumps(dict(train=TRAIN,cal=CAL,test=TEST,selected=chosen,cuts=cuts,
        raw_cal=RAW_CAL,notice_cal=NOTICE_CAL,search=logs),indent=2))
    print("SELECTED",chosen,results[chosen],flush=True);del frames,ps
    rows=[];eps=[];alerts=[];diag=[];trans=[]
    for seed in TEST:
        d,p=V.read(root,seed);p=variants(d,p);p["selected"]=p[chosen]
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text());trans.append(tr)
        for n,c in cuts.items():
            m,e,a=T.measure(d,p[n],c,n,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a);diag.extend(diagnostics(d,p[n],c,e,n,seed))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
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
    pairs=[H.paired(e,"mil","row")]+[H.paired(e,"selected",b) for b in ("local_recal","normalized_frozen","frozen_recal")]
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),("compromise",comp),
                ("compromise_detail",detail),("alerts",pd.DataFrame(alerts)),("diagnostics",dg),("truthful_misses",why),
                ("paired",pd.DataFrame(pairs)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nTRUTHFUL_MISSES\n",why.to_string(index=False),
          "\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("train","score","evaluate"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--arm",choices=ARMS);p.add_argument("--seed",type=int)
    for n in ("frozen","models","prior","episode-models","pilot"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":fit(a.root,a.pilot,a.output,a.arm)
    elif a.mode=="score":score(a.root,a.seed,a.frozen,a.models,a.prior,a.episode_models,a.output)
    else:evaluate(a.root,a.prior,a.output)
if __name__=="__main__":main()
