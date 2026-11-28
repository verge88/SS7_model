"""v0.19: relative spatial localization and conditional score calibration.

Frozen v0.6 estimators, original KIE payload, and unchanged event simulator.
Reference maps fit only independent benign worlds; historical adaptation is
causal, unsupervised, and never uses labels. No previous test worlds enter.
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
from . import evidence_development as Q
from . import exposure_development as B
from . import hybrid_development as H

REF=Q.REF
NEW_CAL=tuple(range(49101,49109))
CAL=Q.CAL+NEW_CAL
TEST=tuple(range(49201,49209))
assert len(set(REF+CAL+TEST))==28
assert not set(REF+CAL+TEST)&set(Q.TEST+B.TEST+J.TEST+N.TEST)
HEADS=N.HEADS
ROLES=V.ROLES
CANDIDATES=("joint_frozen","role","spatial","adaptive")
RAW_CAL=12.
NOTICE_CAL=1.5
HISTORY=240
GAP=20
MISSING=-1e6
BEHAVIOR="compromise_behavior"
TRANSFORM=tuple(h for h in HEADS if h!="compromise")

def reference(root):
    chunks={h:{r:[] for r in ROLES} for h in TRANSFORM}
    for seed in REF:
        d,p=V.read(root,seed);assert d.episode.lt(0).all()
        for h in TRANSFORM:
            for role in ROLES:
                ix=d.role.eq(role).to_numpy()&p["fresh"].astype(bool)
                chunks[h][role].append(p["frozen:"+h][ix])
    return {h:{r:V.tail_map(np.concatenate(x)) for r,x in q.items()} for h,q in chunks.items()}

def role_score(d,x,fresh,maps):
    out=np.full(len(d),np.nan)
    for r in ROLES:
        ix=d.role.eq(r).to_numpy()&fresh
        out[ix]=V.transform(x[ix],maps[r])
    return out

def spatial(d,z,adj):
    """Same-epoch leave-self-out neighborhood median, comparable role scale.
    Missing peers do not create an anomaly by themselves."""
    wide=pd.DataFrame(dict(n=d.nid,t=d.t,z=z)).pivot(index="t",columns="n",values="z")
    nodes=list(wide);x=wide.to_numpy(float);out=x.copy()
    for j,n in enumerate(nodes):
        ix=[nodes.index(k) for k in adj[str(n)] if k in nodes and k!=n]
        if not ix:continue
        v=x[:,ix];ok=np.isfinite(v).any(axis=1)
        med=np.zeros(len(v));med[ok]=np.nanmedian(v[ok],axis=1)
        # Keep absolute anomaly evidence, attenuate only shared elevation.
        out[:,j]=x[:,j]-.5*med
    i=wide.index.get_indexer(d.t);j=wide.columns.get_indexer(d.nid)
    assert (i>=0).all() and (j>=0).all()
    return out[i,j]

def adaptive(d,x,z,fresh):
    """Own past score baseline: 240 thirty-second windows = two hours.
    No labels or future values; a fixed gap excludes recent observations."""
    # Logit preserves differences near saturated classifier probabilities.
    p=np.clip(np.asarray(x,float),1e-8,1-1e-8)
    l=pd.Series(np.log(p/(1-p)),index=d.index).where(fresh)
    g=D.groups(d);past=l.groupby(g,sort=False).shift(GAP)
    median=past.groupby(g,sort=False).transform(lambda s:s.rolling(HISTORY,min_periods=60).median())
    upper=past.groupby(g,sort=False).transform(lambda s:s.rolling(HISTORY,min_periods=60).quantile(.9))
    delta=(l-median)/(upper-median).clip(lower=1.)
    # Fall back to the fixed role evidence until adequate history exists.
    a=.5*z+.5*delta.to_numpy(float)
    return np.where(np.isfinite(delta),a,z)

def filled(x):return np.where(np.isfinite(x),x,MISSING).astype(np.float64)

def variants(d,p,maps,adj):
    raw={h:np.asarray(p["frozen:"+h],float) for h in HEADS}
    fresh=p["fresh"].astype(bool)
    z={h:role_score(d,raw[h],fresh,maps[h]) for h in TRANSFORM}
    role={h:filled(z[h]) if h in z else raw[h] for h in HEADS}
    space=dict(role,compromise_behavior=filled(spatial(d,z[BEHAVIOR],adj)))
    adapt={h:filled(adaptive(d,raw[h],z[h],fresh)) if h in z else raw[h] for h in HEADS}
    return {"normalized_frozen":raw,"v11_frozen":raw,"v14_frozen":raw,
        "joint_frozen":raw,"role":role,"spatial":space,"adaptive":adapt,
        "local_frozen":{"all":p["local"]},"local_recal":{"all":p["local"]}}

def score(root,seed,frozen,models,prior,out):
    Q.score(root,seed,frozen,models,prior,out)

def run_cal(root,prior,prior11,prior14,out):
    maps=reference(root);joblib.dump(maps,out/"reference.joblib",compress=2)
    saved=json.loads((prior/"selection.json").read_text())["cuts"]
    v11=json.loads((prior11/"selection.json").read_text())["cuts"]
    v14=json.loads((prior14/"selection.json").read_text())["cuts"]
    cuts={"normalized_frozen":saved["selected"],"v11_frozen":v11["selected"],
          "v14_frozen":v14["selected"],"local_frozen":saved["local_extended"]}
    frames=[];ps=[]
    for seed in CAL:
        d,p=V.read(root,seed);adj=json.loads((root/f"score-{seed}"/"transport.json").read_text())["adjacency"]
        frames.append(d);ps.append(variants(d,p,maps,adj))
    J.RAW_CAL,J.NOTICE_CAL=RAW_CAL,NOTICE_CAL
    logs={};results={}
    for n in CANDIDATES:
        ss=[p[n] for p in ps]
        anchors=[cuts[x] for x in ("normalized_frozen","v11_frozen","v14_frozen")]
        if n!="joint_frozen":
            # Never reuse thresholds in a transformed score space.
            anchors=[{h:(max(float(np.max(p[h])) for p in ss) if h in TRANSFORM else c[h]) for h in HEADS} for c in anchors]
        cuts[n],results[n],logs[n]=J.choose(frames,ss,anchors)
        print("CAL_VARIANT",n,results[n],flush=True)
    cuts["local_recal"],_,logs["local_recal"]=E.choose(frames,[p["local_recal"] for p in ps],"local_recal")
    for n in ("normalized_frozen","v11_frozen","v14_frozen"):
        ss=[p[n] for p in ps];c=cuts[n];r=S.result(frames,ss,c,n)
        r["total_raw"]=sum(len(D.budget_counts(d,p,c)[0])/D.duration(d) for d,p in zip(frames,ss))
        if D.feasible(frames,ss,c,RAW_CAL,NOTICE_CAL):results[n]=r
    chosen=max(results,key=lambda n:J.quality(results[n]));cuts["selected"]=cuts[chosen]
    (out/"selection.json").write_text(json.dumps(dict(reference=REF,cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs,
        raw_cal=RAW_CAL,notice_cal=NOTICE_CAL,history=HISTORY,gap=GAP),indent=2))
    print("SELECTED",chosen,results[chosen],flush=True)
    return cuts,chosen,maps

def evaluate(root,prior,prior11,prior14,out):
    cuts,selected,maps=run_cal(root,prior,prior11,prior14,out)
    rows=[];eps=[];alerts=[];diag=[];trans=[];head_audit=[]
    for seed in TEST:
        d,p=V.read(root,seed)
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        vv=variants(d,p,maps,tr["adjacency"]);vv["selected"]=vv[selected]
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for n,c in cuts.items():
            pp=vv[n]
            m,e,a=T.measure(d,pp,c,n,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a);diag.extend(E.diagnostics(d,pp,c,e,n,seed))
            normal=d.episode.lt(0).to_numpy();raw,false=D.budget_counts(d,pp,c)
            for h,x in pp.items():
                head_audit.append(dict(seed=seed,model=n,head=h,raw_head=int((normal&(np.asarray(x,float)>c[h])).sum()),raw_union=len(raw),
                    false_head=sum(k==h for _,k in false),threshold=float(c[h]),score_max=float(np.max(x))))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    ha=pd.DataFrame(head_audit);ha.to_csv(out/"head_audit.csv",index=False)
    print("HEAD_AUDIT_WORST_WORLD\n",ha.loc[ha.model.eq("selected")].sort_values("raw_head",ascending=False).head(16).to_string(index=False),flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps);dg=pd.DataFrame(diag)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    why=dg[(dg.attack=="compromise")&(dg["mode"]=="truthful")].groupby(["model","reason"]).size().unstack(fill_value=0).reset_index()
    pairs=[H.paired(e,"spatial","role"),H.paired(e,"adaptive","role"),H.paired(e,"role","joint_frozen")]+[H.paired(e,"selected",b) for b in ("local_recal","v14_frozen")]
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
