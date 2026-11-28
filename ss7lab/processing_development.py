"""v0.27: identifiable target-local processing degradation.

Earlier experiments showed that truthful compromise of a transit STP could be
non-identifiable: the labelled target was selected by route membership but had
no unique local state change. v0.27 repairs that simulation abstraction while
preserving the attack schedule, attack classes, compromise modes, KIE schema,
hierarchical polling, and operational alert semantics.

The optional simulator node-processing mode introduces only generic local
processing-capacity degradation at the compromised target. This file compares
the frozen v0.24 detector with fresh role specialists trained on such worlds.
TEST is never used for fitting, threshold calibration, or candidate selection.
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
from . import episode_development as E
from . import joint_development as J
from . import rolecut_development as R
from . import focus_development as F
from . import hybrid_development as H

TRAIN=tuple(range(57001,57009))
CAL=tuple(range(57101,57109))
TEST=tuple(range(57201,57209))
assert len(set(TRAIN+CAL+TEST))==24
assert not set(TRAIN+CAL+TEST)&set(F.TRAIN+F.CAL+F.TEST+N.TRAIN+N.CAL+N.TEST)
HEADS=N.HEADS
ROLES=V.ROLES
BEHAVIOR=F.BEHAVIOR
ARMS=("base","temporal")
CANDIDATES=("v24","stp_temporal","spstp_temporal","all_base","all_temporal")
SPLIT={n:(BEHAVIOR,) for n in CANDIDATES}
RAW_CAL=F.RAW_CAL
NOTICE_CAL=F.NOTICE_CAL
META=set(N.META+["profile","uid","hard"])
FORBIDDEN=("local_","tap_","audit","exposure")

def load(root,seed,temporal=True):
    d=N.load(root,seed)
    return T.augment(d) if temporal else d

def columns(d,arm):
    base=F.columns(d)
    if arm=="base":
        c=base
    else:
        c=base+[x for x in d if x.startswith("behavior_")]
    c=list(dict.fromkeys(c))
    assert c and not set(c)&META
    assert not any(x.startswith(FORBIDDEN) for x in c)
    return c

def sample(d,seed,arm,hard_model):
    c=columns(d,arm)
    y=T.truth(d,BEHAVIOR).astype(bool)
    ok=T.usable(d,BEHAVIOR)&d.kie_received.eq(1).to_numpy()&d.kie_age.eq(0).to_numpy()
    hard_score=T.predict(d,hard_model)
    items=[]
    for ri,role in enumerate(ROLES):
        mask=ok&d.role.eq(role).to_numpy()
        pos=np.flatnonzero(mask&y)
        normal=np.flatnonzero(mask&~y&d.episode.lt(0).to_numpy())
        other=np.flatnonzero(mask&~y&d.episode.ge(0).to_numpy())
        assert len(pos) and len(normal),(seed,role,len(pos),len(normal))
        rng=np.random.default_rng(np.random.SeedSequence([seed,ri,270]))
        random=rng.choice(normal,min(5000,len(normal)),replace=False)
        hard=normal[np.argsort(-hard_score[normal],kind="stable")[:1500]]
        ix=np.unique(np.r_[pos,other,random,hard])
        q=d.iloc[ix];z=y[ix]
        w=np.ones(len(ix),float)
        count=q.loc[z,"episode"].value_counts()
        w[z]=1/q.loc[z,"episode"].map(count).to_numpy()
        w[(~z)&np.isin(ix,hard)]*=3.
        # Equal class mass per role/world; positive mass also equal per episode.
        w[z]*=.5/w[z].sum();w[~z]*=.5/w[~z].sum()
        x=q[c].to_numpy(np.float32,copy=True);x[~np.isfinite(x)]=np.nan
        items.append((role,x,z,w))
        print("SAMPLE",arm,seed,role,len(ix),int(z.sum()),len(hard),len(c),flush=True)
    return c,items

def fit(root,out,arm,hard_path):
    hard=joblib.load(hard_path/(BEHAVIOR+".joblib"))
    all_data={r:[] for r in ROLES};cols=None
    for seed in TRAIN:
        d=load(root,seed,temporal=True)
        c,items=sample(d,seed,arm,hard)
        if cols is None:cols=c
        assert c==cols
        for role,x,y,w in items:all_data[role].append((x,y,w))
        del d,items
    models={}
    for role,q in all_data.items():
        x=np.concatenate([v[0] for v in q]);y=np.concatenate([v[1] for v in q])
        w=np.concatenate([v[2] for v in q]);w*=len(w)/w.sum()
        # sklearn 1.8 HistGradientBoosting may reject a feature that has only
        # one finite value inside a role. Such columns contain no role-local
        # information anyway, so prune only constant/all-missing columns here.
        finite=np.isfinite(x);count=finite.sum(axis=0)
        lo=np.full(x.shape[1],np.nan);hi=np.full(x.shape[1],np.nan)
        valid=count>0
        if valid.any():
            lo[valid]=np.nanmin(x[:,valid],axis=0)
            hi[valid]=np.nanmax(x[:,valid],axis=0)
        keep=(count>=2)&(lo<hi)
        role_cols=[c for c,k in zip(cols,keep) if k]
        assert role_cols and keep.sum()<len(cols),(role,int(keep.sum()),len(cols))
        x=x[:,keep]
        m=HistGradientBoostingClassifier(
            max_iter=90,max_leaf_nodes=15,min_samples_leaf=40,
            l2_regularization=9,learning_rate=.07,
            early_stopping=False,random_state=57270)
        m.fit(x,y.astype(int),sample_weight=w)
        models[role]=(role_cols,m)
        print("FIT",arm,role,len(x),int(y.sum()),len(role_cols),len(cols)-len(role_cols),flush=True)
    joblib.dump(models,out/(arm+".joblib"),compress=2)
    (out/"features.json").write_text(json.dumps(dict(
        arm=arm,train=TRAIN,features=cols,roles=ROLES,
        estimator=dict(max_iter=90,max_leaf_nodes=15,min_samples_leaf=40,
                       l2_regularization=9,learning_rate=.07)),indent=2))

def replace_roles(d,raw,models,roles):
    out=np.asarray(raw,float).copy()
    fresh=d.kie_received.eq(1).to_numpy()&d.kie_age.eq(0).to_numpy()
    for role in roles:
        ix=np.flatnonzero(d.role.eq(role).to_numpy())
        assert len(ix)
        q=d.iloc[ix];a=T.predict(q,models[role]);a[~fresh[ix]]=0.
        out[ix]=a
    return out

def score(root,seed,frozen,models,prior,baseline,processingmodels,out):
    V.save_scores(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed)
    q=load(root,seed,temporal=True);assert q[N.META].equals(d)
    raw=np.asarray(p["frozen:"+BEHAVIOR],float)

    old=joblib.load(baseline/"specialist.joblib")
    p["processing:v24"]=F.replace_scores(q,raw,old)

    base=joblib.load(processingmodels/"processing-base"/"base.joblib")
    temporal=joblib.load(processingmodels/"processing-temporal"/"temporal.joblib")
    p["processing:stp_temporal"]=replace_roles(q,p["processing:v24"],temporal,("STP",))
    p["processing:spstp_temporal"]=replace_roles(q,raw,temporal,("SP","STP"))
    p["processing:all_base"]=replace_roles(q,raw,base,ROLES)
    p["processing:all_temporal"]=replace_roles(q,raw,temporal,ROLES)
    np.savez_compressed(out/"scores.npz",**p)
    print("PROCESSING_SCORED",seed,len(d),flush=True)

def variants(p):
    raw={h:np.asarray(p["frozen:"+h],np.float64) for h in HEADS}
    loc={"all":np.asarray(p["local"],np.float64)}
    out={"normalized_frozen":raw,"v11_frozen":raw,"v14_frozen":raw,
         "joint_frozen":raw,"local_frozen":loc,"local_recal":loc}
    for n in CANDIDATES:
        out[n]=dict(raw,compromise_behavior=np.asarray(p["processing:"+n],np.float64))
    return out

def operational(d,v,model,c):
    if model.startswith("local_"):return v[model],c
    if model in SPLIT:return R.collapse(d,v[model],c,SPLIT[model])
    return v[model],c

def _disabled_anchors(expanded,anchors):
    aa=[R.expand_cuts(c,(BEHAVIOR,)) for c in anchors]
    for c in aa:
        for role in ROLES:
            h=BEHAVIOR+"@"+role
            c[h]=max(float(np.max(p[h])) for p in expanded)
    return aa

def run_cal(root,prior,prior11,prior14,out):
    saved=json.loads((prior/"selection.json").read_text())["cuts"]
    v11=json.loads((prior11/"selection.json").read_text())["cuts"]
    v14=json.loads((prior14/"selection.json").read_text())["cuts"]
    cuts={"normalized_frozen":saved["selected"],"v11_frozen":v11["selected"],
          "v14_frozen":v14["selected"],"local_frozen":saved["local_extended"]}
    cal=[V.read(root,s) for s in CAL]
    frames=[d for d,p in cal];ps=[variants(p) for d,p in cal];del cal
    raw=[v["joint_frozen"] for v in ps]
    J.RAW_CAL,J.NOTICE_CAL=RAW_CAL,NOTICE_CAL
    logs={};results={}
    anchors=[cuts[x] for x in ("normalized_frozen","v11_frozen","v14_frozen")]
    cuts["joint_frozen"],results["joint_frozen"],logs["joint_frozen"]=J.choose(
        frames,raw,anchors)
    print("CAL_VARIANT","joint_frozen",results["joint_frozen"],flush=True)
    anchors.append(cuts["joint_frozen"])

    for name in CANDIDATES:
        orig=[v[name] for v in ps]
        expanded=[R.expand(d,p,(BEHAVIOR,)) for d,p in zip(frames,orig)]
        aa=_disabled_anchors(expanded,anchors)
        # Once v24 is calibrated, it is a valid CAL-only fallback for the
        # unchanged ordinary heads. Behavior thresholds remain disabled when
        # score spaces differ.
        if "v24" in cuts and name!="v24":
            q=R.expand_cuts(cuts["v24"],(BEHAVIOR,))
            for role in ROLES:
                h=BEHAVIOR+"@"+role
                q[h]=max(float(np.max(p[h])) for p in expanded)
            aa.append(q)
        c,r,logs[name]=J.choose(frames,expanded,aa)
        cuts[name],results[name]=c,r
        collapsed=[];zero=None
        for d,p in zip(frames,orig):
            R.exact_equivalence(d,p,c,(BEHAVIOR,))
            m,zero=R.collapse(d,p,c,(BEHAVIOR,));collapsed.append(m)
        assert D.feasible(frames,collapsed,zero,RAW_CAL,NOTICE_CAL)
        exact=S.result(frames,collapsed,zero,name)
        for k in ("recall","macro","worst","truthful","worst_raw","worst_notice"):
            assert np.isclose(exact[k],r[k]),(name,k,exact[k],r[k])
        print("CAL_VARIANT",name,r,flush=True)

    cuts["local_recal"],_,logs["local_recal"]=E.choose(
        frames,[v["local_recal"] for v in ps],"local_recal")
    for n in ("normalized_frozen","v11_frozen","v14_frozen"):
        c=cuts[n];r=S.result(frames,raw,c,n)
        r["total_raw"]=sum(len(D.budget_counts(d,p,c)[0])/D.duration(d)
                           for d,p in zip(frames,raw))
        if D.feasible(frames,raw,c,RAW_CAL,NOTICE_CAL):results[n]=r

    chosen=max(results,key=lambda n:J.quality(results[n]))
    cuts["selected"]=cuts[chosen]
    (out/"selection.json").write_text(json.dumps(dict(
        train=TRAIN,cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs,
        raw_cal=RAW_CAL,notice_cal=NOTICE_CAL,candidates=CANDIDATES,
        simulation="node_processing"),indent=2))
    pd.DataFrame([dict(model=n,**r) for n,r in results.items()]).to_csv(
        out/"calibration.csv",index=False)
    print("SELECTED",chosen,results[chosen],flush=True)
    return cuts,chosen

def evaluate(root,prior,prior11,prior14,out):
    cuts,selected=run_cal(root,prior,prior11,prior14,out)
    rows=[];eps=[];alerts=[];diag=[];trans=[];frontier=[];head_audit=[]
    for seed in TEST:
        d,p=V.read(root,seed);vv=variants(p)
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        assert tr.get("node_processing") is True
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for name in CANDIDATES:
            frontier.extend(F.role_frontier(d,vv[name][BEHAVIOR],seed,name))
        for n,c in cuts.items():
            model=selected if n=="selected" else n
            pp,cc=operational(d,vv,model,c)
            if model in SPLIT:R.exact_equivalence(d,vv[model],c,SPLIT[model])
            m,e,a=T.measure(d,pp,cc,n,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a)
            diag.extend(E.diagnostics(d,pp,cc,e,n,seed))
            normal=d.episode.lt(0).to_numpy();rawc,false=D.budget_counts(d,pp,cc)
            for h,x in pp.items():
                for role in ROLES:
                    mask=d.role.eq(role).to_numpy()
                    threshold=(c[h+"@"+role] if model in SPLIT and h in SPLIT[model]
                               else c[h])
                    head_audit.append(dict(
                        seed=seed,model=n,head=h,role=role,
                        raw_head=int((normal&mask&(np.asarray(x,float)>cc[h])).sum()),
                        raw_union=len(rawc),
                        false_head=sum(k==h and mask[i] for i,k in false),
                        threshold=float(threshold),
                        score_max=float(np.max(x[mask])) if mask.any() else np.nan))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)

    f=pd.DataFrame(frontier);f.to_csv(out/"role_frontier.csv",index=False)
    print("ROLE_FRONTIER\n",f.groupby(["model","raw_budget"])[
        ["episodes","shared_hits","role_hits","solo_SP","solo_STP","solo_SCP","solo_IGW"]
    ].sum().reset_index().to_string(index=False),flush=True)
    pd.DataFrame(head_audit).to_csv(out/"head_audit.csv",index=False)

    m=pd.DataFrame(rows);e=pd.DataFrame(eps);dg=pd.DataFrame(diag)
    summary=m.groupby("model").agg(
        worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
        recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),
        worst_raw=("raw_day","max"),notice_day=("notice_day","mean"),
        worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(
        episodes=("episode","count"),detected=("detected","sum"),
        recall=("detected","mean"),typed_recall=("typed","mean"),
        delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(
        macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(
        ["model","role","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    why=dg[(dg.attack=="compromise")&(dg["mode"]=="truthful")].groupby(
        ["model","reason"]).size().unstack(fill_value=0).reset_index()

    pairs=[H.paired(e,"selected","v24"),
           H.paired(e,"selected","joint_frozen"),
           H.paired(e,"selected","v14_frozen")]
    if selected in CANDIDATES:
        for n in CANDIDATES:
            if n!=selected:pairs.append(H.paired(e,selected,n))
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last

    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),
                ("by_attack",by),("compromise_detail",comp),
                ("alerts",pd.DataFrame(alerts)),("diagnostics",dg),
                ("truthful_misses",why),("paired",pd.DataFrame(pairs)),
                ("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),
          "\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE DETAIL\n",comp.to_string(index=False),
          "\nTRUTHFUL MISSES\n",why.to_string(index=False),
          "\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("train","score","evaluate"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int)
    p.add_argument("--arm",choices=ARMS)
    for n in ("hard","frozen","models","prior","baseline","processingmodels",
              "prior11","prior14"):
        p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":fit(a.root,a.output,a.arm,a.hard)
    elif a.mode=="score":
        score(a.root,a.seed,a.frozen,a.models,a.prior,a.baseline,
              a.processingmodels,a.output)
    else:evaluate(a.root,a.prior,a.prior11,a.prior14,a.output)

if __name__=="__main__":main()
