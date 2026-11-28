"""v0.16: bounded sequential evidence from frozen KIE scores.

Independent benign reference worlds provide role-conditioned empirical
score survival maps. Scan values are evidence statistics, not calibrated
likelihood ratios: temporally dependent observations are calibrated jointly.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import detectors as D
from . import temporal_development as T
from . import normalized_development as N
from . import tail_development as V
from . import sequential_development as S
from . import episode_development as E
from . import joint_development as J
from . import edge_development as B
from . import hybrid_development as H

REF=tuple(range(46001,46005))
CAL=tuple(range(46101,46109))
TEST=tuple(range(46201,46209))
assert len(set(REF+CAL+TEST))==20
assert not set(REF+CAL+TEST)&set(B.TRAIN+B.CAL+B.TEST+J.CAL+J.TEST+N.TRAIN+N.CAL+N.TEST)
HEADS=N.HEADS
ROLES=V.ROLES
CANDIDATES=("joint_frozen","mean","scan","scan_fused")
RAW_CAL=12.
NOTICE_CAL=1.5
WINDOWS=(5,10,20,40)
ALPHA=.35
MAX_EVIDENCE=4.
KEYS=("new:compromise_behavior","old:compromise_behavior","generic")

def reference(root):
    chunks={k:{r:[] for r in ROLES} for k in KEYS}
    for seed in REF:
        d,p=V.read(root,seed)
        assert d.episode.lt(0).all()
        for k in KEYS:
            for role in ROLES:
                ix=d.role.eq(role).to_numpy()&p["fresh"].astype(bool)
                chunks[k][role].append(p[k][ix])
    maps={k:{r:np.sort(np.concatenate(v)) for r,v in q.items()} for k,q in chunks.items()}
    assert all(len(x)>100 and np.isfinite(x).all() for q in maps.values() for x in q.values())
    return maps

def evidence(x,ref):
    # Conservative tied empirical survival. Cap individual contributions
    # to prevent an isolated high score dominating an entire trajectory.
    n=len(ref);rank=np.searchsorted(ref,x,side="left")
    p=(n-rank+1)/(n+1)
    return np.clip(np.log(ALPHA)+(ALPHA-1)*np.log(p),-MAX_EVIDENCE,MAX_EVIDENCE)

def role_evidence(d,p,maps,key):
    out=np.full(len(d),np.nan)
    for role in ROLES:
        ix=d.role.eq(role).to_numpy()&p["fresh"].astype(bool)
        out[ix]=evidence(p[key][ix],maps[key][role])
    return out

def groups(d,z):
    # Reset on node changes, nonconsecutive time, or missing report.
    valid=pd.Series(np.isfinite(z),index=d.index)
    return (D.groups(d).ne(D.groups(d).shift())|~valid|~valid.shift(fill_value=False)).cumsum()

def sequential(d,z,kind):
    g=groups(d,z);x=pd.Series(z,index=d.index)
    if kind=="mean":
        # Identical role evidence and validity; no scan across durations.
        q=x.groupby(g,sort=False).transform(lambda s:s.rolling(10,min_periods=5).mean())
    elif kind=="scan":
        # Finite-horizon, causal positive-evidence scan. A single
        # extreme window cannot satisfy the full-window requirements.
        values=[]
        for w in WINDOWS:
            v=x.groupby(g,sort=False).transform(lambda s:s.rolling(w,min_periods=w).sum())
            values.append(v.to_numpy()/np.sqrt(w))
        q=pd.DataFrame(np.column_stack(values),index=d.index).max(axis=1,skipna=True)
    else:raise ValueError(kind)
    return q.where(np.isfinite(z)).fillna(-1e6).to_numpy(float)

def variants(d,p,maps):
    base={h:p["frozen:"+h] for h in HEADS}
    z=role_evidence(d,p,maps,KEYS[0])
    zz=np.mean(np.column_stack([role_evidence(d,p,maps,k) for k in KEYS]),axis=1)
    return {"normalized_frozen":base,"v11_frozen":base,"v14_frozen":base,
        "joint_frozen":base,"mean":dict(base,compromise_behavior=sequential(d,z,"mean")),
        "scan":dict(base,compromise_behavior=sequential(d,z,"scan")),
        "scan_fused":dict(base,compromise_behavior=sequential(d,zz,"scan")),
        "local_frozen":{"all":p["local"]},"local_recal":{"all":p["local"]}}

def score(root,seed,frozen,models,prior,out):
    V.save_scores(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed)
    x=pd.read_pickle(root/f"world-{seed}"/"observed.pkl").sort_values(["nid","t"]).reset_index(drop=True)
    x=x.loc[x.t>=D.WARM].reset_index(drop=True)
    assert x[N.META].equals(d)
    p["fresh"]=(x.kie_received.eq(1)&x.kie_age.eq(0)).to_numpy(np.uint8)
    np.savez_compressed(out/"scores.npz",**p)
    print("SEQUENTIAL_SCORED",seed,len(d),int(p["fresh"].sum()),flush=True)

def run_cal(root,prior,prior11,prior14,out):
    maps=reference(root);joblib.dump(maps,out/"reference.joblib",compress=2)
    saved=json.loads((prior/"selection.json").read_text())["cuts"]
    v11=json.loads((prior11/"selection.json").read_text())["cuts"]
    v14=json.loads((prior14/"selection.json").read_text())["cuts"]
    cuts={"normalized_frozen":saved["selected"],"v11_frozen":v11["selected"],
          "v14_frozen":v14["selected"],"local_frozen":saved["local_extended"]}
    cal=[V.read(root,s) for s in CAL];frames=[d for d,p in cal]
    ps=[variants(d,p,maps) for d,p in cal];del cal
    J.RAW_CAL,J.NOTICE_CAL=RAW_CAL,NOTICE_CAL
    logs={};results={}
    for n in CANDIDATES:
        ss=[p[n] for p in ps]
        anchors=[cuts[x] for x in ("normalized_frozen","v11_frozen","v14_frozen")]
        if n!="joint_frozen":
            anchors=[dict(c,compromise_behavior=max(float(np.max(p["compromise_behavior"])) for p in ss)) for c in anchors]
        cuts[n],results[n],logs[n]=J.choose(frames,ss,anchors)
        print("CAL_VARIANT",n,results[n],flush=True)
    cuts["local_recal"],_,logs["local_recal"]=E.choose(frames,[p["local_recal"] for p in ps],"local_recal")
    for n in ("normalized_frozen","v11_frozen","v14_frozen"):
        ss=[p[n] for p in ps];c=cuts[n];r=S.result(frames,ss,c,n)
        r["total_raw"]=sum(len(D.budget_counts(d,p,c)[0])/D.duration(d) for d,p in zip(frames,ss))
        if D.feasible(frames,ss,c,RAW_CAL,NOTICE_CAL):results[n]=r
    chosen=max(results,key=lambda n:J.quality(results[n]));cuts["selected"]=cuts[chosen]
    (out/"selection.json").write_text(json.dumps(dict(reference=REF,cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs,
        raw_cal=RAW_CAL,notice_cal=NOTICE_CAL,windows=WINDOWS,alpha=ALPHA,max_evidence=MAX_EVIDENCE),indent=2))
    print("SELECTED",chosen,results[chosen],flush=True)
    return cuts,chosen,maps

def evaluate(root,prior,prior11,prior14,out):
    cuts,selected,maps=run_cal(root,prior,prior11,prior14,out)
    rows=[];eps=[];alerts=[];diag=[];trans=[]
    for seed in TEST:
        d,p=V.read(root,seed);vv=variants(d,p,maps);vv["selected"]=vv[selected]
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for n,c in cuts.items():
            pp=vv[n]
            m,e,a=T.measure(d,pp,c,n,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a);diag.extend(E.diagnostics(d,pp,c,e,n,seed))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps);dg=pd.DataFrame(diag)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    why=dg[(dg.attack=="compromise")&(dg["mode"]=="truthful")].groupby(["model","reason"]).size().unstack(fill_value=0).reset_index()
    pairs=[H.paired(e,"scan","mean"),H.paired(e,"scan","joint_frozen")]+[H.paired(e,"selected",b) for b in ("local_recal","v14_frozen")]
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
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("score","evaluate"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--seed",type=int)
    for n in ("frozen","models","prior","prior11","prior14"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="score":score(a.root,a.seed,a.frozen,a.models,a.prior,a.output)
    else:evaluate(a.root,a.prior,a.prior11,a.prior14,a.output)
if __name__=="__main__":main()
