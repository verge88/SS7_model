"""v0.24: role-specific SP/STP behavioral classifiers.

Identical training sample and role/world/class weights in pooled and
specialist arms. Hard negatives from an independently frozen model.
Role-constrained diagnostic frontier is computed after selection only.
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
from . import rank_development as P
from . import covariance_development as Q
from . import hybrid_development as H

TRAIN=P.TRAIN
CAL=tuple(range(54101,54109))
TEST=tuple(range(54201,54209))
assert len(set(TRAIN+CAL+TEST))==24
assert not set(CAL+TEST)&set(Q.CAL+Q.TEST+P.CAL+P.TEST+N.TRAIN+N.CAL+N.TEST)
HEADS=N.HEADS
ROLES=V.ROLES
FOCUS=("SP","STP")
BEHAVIOR="compromise_behavior"
ARMS=("pooled","specialist")
SPLIT={n:(BEHAVIOR,) for n in ("role_frozen",)+ARMS}
CANDIDATES=("joint_frozen","role_frozen")+ARMS
RAW_CAL=12.
NOTICE_CAL=1.5

def columns(d):
    c=[x for x in N.cols(d,BEHAVIOR) if "_context_" not in x and not x.endswith(("_z10","_z60"))]
    assert c and not set(c)&set(N.META)
    assert not any(x.startswith(("local_","tap_","audit","exposure")) for x in c)
    return c

def sample(d,seed,hard_model):
    c=columns(d)
    y=T.truth(d,BEHAVIOR).astype(bool)
    ok=T.usable(d,BEHAVIOR)&d.kie_received.eq(1).to_numpy()&d.kie_age.eq(0).to_numpy()
    p=T.predict(d,hard_model);items=[]
    for role in FOCUS:
        mask=ok&d.role.eq(role).to_numpy()
        pos=np.flatnonzero(mask&y)
        normal=np.flatnonzero(mask&~y&d.episode.lt(0).to_numpy())
        other=np.flatnonzero(mask&~y&d.episode.ge(0).to_numpy())
        rng=np.random.default_rng(seed)
        random=rng.choice(normal,min(5000,len(normal)),replace=False)
        hard=normal[np.argsort(-p[normal],kind="stable")[:1500]]
        ix=np.unique(np.r_[pos,other,random,hard]);q=d.iloc[ix]
        z=y[ix];w=np.ones(len(ix),float)
        assert z.any() and (~z).any()
        count=q.loc[z,"episode"].value_counts()
        w[z]=1/q.loc[z,"episode"].map(count).to_numpy()
        w[(~z)&np.isin(ix,hard)]*=3.
        w[z]*=.5/w[z].sum();w[~z]*=.5/w[~z].sum()
        x=q[c].to_numpy(np.float32,copy=True);x[~np.isfinite(x)]=np.nan
        items.append((role,x,z,w))
        print("SAMPLE",seed,role,len(ix),int(z.sum()),len(hard),flush=True)
    return c,items

def fit(root,out,arm,hard_path):
    hard=joblib.load(hard_path/(BEHAVIOR+".joblib"))
    all_data={r:[] for r in FOCUS};cols=None
    for seed in TRAIN:
        d=N.load(root,seed);c,items=sample(d,seed,hard)
        if cols is None:cols=c
        assert c==cols
        for role,x,y,w in items:all_data[role].append((x,y,w))
        del d,items
    models={}
    groups={"all":sum([all_data[r] for r in FOCUS],[])} if arm=="pooled" else all_data
    for role,q in groups.items():
        x=np.concatenate([v[0] for v in q]);y=np.concatenate([v[1] for v in q])
        w=np.concatenate([v[2] for v in q]);w*=len(w)/w.sum()
        m=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=40,
            l2_regularization=9,learning_rate=.07,early_stopping=False,random_state=54000)
        m.fit(x,y.astype(int),sample_weight=w);models[role]=(cols,m)
        print("FIT",arm,role,len(x),int(y.sum()),len(cols),flush=True)
    joblib.dump(models,out/(arm+".joblib"),compress=2)
    (out/"features.json").write_text(json.dumps(dict(arm=arm,train=TRAIN,features=cols,roles=FOCUS),indent=2))

def replace_scores(d,raw,models):
    out=np.asarray(raw,float).copy()
    fresh=d.kie_received.eq(1).to_numpy()&d.kie_age.eq(0).to_numpy()
    for role in FOCUS:
        ix=np.flatnonzero(d.role.eq(role).to_numpy())
        q=d.iloc[ix];m=models.get(role,models.get("all"))
        assert m is not None
        a=T.predict(q,m);a[~fresh[ix]]=0.
        out[ix]=a
    return out

def score(root,seed,frozen,models,prior,focusmodels,out):
    V.save_scores(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed);q=N.load(root,seed);assert q[N.META].equals(d)
    for arm in ARMS:
        p["focus:"+arm]=replace_scores(q,p["frozen:"+BEHAVIOR],joblib.load(focusmodels/arm/(arm+".joblib")))
    np.savez_compressed(out/"scores.npz",**p)
    print("FOCUS_SCORED",seed,len(d),flush=True)

def variants(p):
    raw={h:np.asarray(p["frozen:"+h],np.float64) for h in HEADS}
    loc={"all":np.asarray(p["local"],np.float64)}
    return {"normalized_frozen":raw,"v11_frozen":raw,"v14_frozen":raw,"joint_frozen":raw,"role_frozen":raw,
        **{n:dict(raw,compromise_behavior=p["focus:"+n]) for n in ARMS},
        "local_frozen":loc,"local_recal":loc}

def operational(d,v,model,c):
    if model in SPLIT:return R.collapse(d,v[model],c,SPLIT[model])
    return v[model],c

def run_cal(root,prior,prior11,prior14,out):
    saved=json.loads((prior/"selection.json").read_text())["cuts"]
    v11=json.loads((prior11/"selection.json").read_text())["cuts"]
    v14=json.loads((prior14/"selection.json").read_text())["cuts"]
    cuts={"normalized_frozen":saved["selected"],"v11_frozen":v11["selected"],
          "v14_frozen":v14["selected"],"local_frozen":saved["local_extended"]}
    cal=[V.read(root,s) for s in CAL];frames=[d for d,p in cal];ps=[variants(p) for d,p in cal];del cal
    raw=[v["joint_frozen"] for v in ps]
    J.RAW_CAL,J.NOTICE_CAL=RAW_CAL,NOTICE_CAL
    logs={};results={}
    anchors=[cuts[x] for x in ("normalized_frozen","v11_frozen","v14_frozen")]
    cuts["joint_frozen"],results["joint_frozen"],logs["joint_frozen"]=J.choose(frames,raw,anchors)
    anchors.append(cuts["joint_frozen"])
    for n,split in SPLIT.items():
        orig=[v[n] for v in ps];ss=[R.expand(d,p,split) for d,p in zip(frames,orig)]
        aa=[R.expand_cuts(c,split) for c in anchors]
        if n!="role_frozen":
            aa.append(dict(cuts["role_frozen"]))
            for c in aa:
                for role in FOCUS:
                    h=BEHAVIOR+"@"+role;c[h]=max(float(np.max(p[h])) for p in ss)
        c,r,logs[n]=J.choose(frames,ss,aa)
        cuts[n],results[n]=c,r
        collapsed=[];zero=None
        for d,p in zip(frames,orig):
            R.exact_equivalence(d,p,c,split)
            m,zero=R.collapse(d,p,c,split);collapsed.append(m)
        assert D.feasible(frames,collapsed,zero,RAW_CAL,NOTICE_CAL)
        exact=S.result(frames,collapsed,zero,n)
        for k in ("recall","macro","worst","truthful","worst_raw","worst_notice"):
            assert np.isclose(exact[k],r[k]),(n,k,exact[k],r[k])
        print("CAL_VARIANT",n,r,flush=True)
    cuts["local_recal"],_,logs["local_recal"]=E.choose(frames,[v["local_recal"] for v in ps],"local_recal")
    for n in ("normalized_frozen","v11_frozen","v14_frozen"):
        c=cuts[n];r=S.result(frames,raw,c,n)
        r["total_raw"]=sum(len(D.budget_counts(d,p,c)[0])/D.duration(d) for d,p in zip(frames,raw))
        if D.feasible(frames,raw,c,RAW_CAL,NOTICE_CAL):results[n]=r
    chosen=max(results,key=lambda n:J.quality(results[n]));cuts["selected"]=cuts[chosen]
    (out/"selection.json").write_text(json.dumps(dict(train=TRAIN,cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs,
        raw_cal=RAW_CAL,notice_cal=NOTICE_CAL,split=SPLIT),indent=2))
    print("SELECTED",chosen,results[chosen],flush=True)
    return cuts,chosen

def hits_at(negative,peaks,budget):
    """Integer raw-window cap, strict comparison, tied scores preserved."""
    x=np.sort(np.asarray(negative,float));p=np.asarray(peaks,float)
    if not len(x):return len(p)
    cut=x[len(x)-budget-1] if budget<len(x) else np.nextafter(x[0],-np.inf)
    return int((p>cut).sum())

def allocate(curves,cap):
    # Exact integer dynamic program for this relaxed, role-separable score.
    dp=np.zeros(cap+1,int)
    for f in curves:
        dp=np.array([max(dp[b-k]+f[k] for k in range(b+1)) for b in range(cap+1)],int)
    return int(dp[cap])

def role_frontier(d,x,seed,model):
    """Diagnostic only: TEST labels and independently optimized per-world
    thresholds; ignores competing heads, notices, cooldown. Shared total
    raw budget allocated exactly across the four roles."""
    x=np.asarray(x,float);ids=d.episode.to_numpy();z=D.confirmation(d,x)
    k=D.PERSIST;good=np.zeros(len(d),bool)
    win=np.lib.stride_tricks.sliding_window_view(ids,k)
    good[k-1:]=(win[:,-1]>=0)&(win==win[:,-1,None]).all(axis=1)
    truth=d.attack.eq("compromise")&d["mode"].eq("truthful")
    ep=d.loc[truth,["episode","role"]].drop_duplicates().copy()
    q=d.loc[truth&good,["episode"]].copy();q["peak"]=z[q.index]
    ep["peak"]=ep.episode.map(q.groupby("episode").peak.max()).fillna(-np.inf)
    records=[]
    for budget in (0,5,12,20,50,100):
        cap=int(np.floor(budget*D.duration(d)+1e-10))
        curves=[]
        for role in ROLES:
            neg=x[(ids<0)&d.role.eq(role).to_numpy()]
            peaks=ep.loc[ep.role.eq(role),"peak"].to_numpy()
            curves.append([hits_at(neg,peaks,b) for b in range(cap+1)])
        shared=hits_at(x[ids<0],ep.peak,cap)
        best=allocate(curves,cap);assert best>=shared
        records.append(dict(seed=seed,model=model,raw_budget=budget,episodes=len(ep),shared_hits=shared,role_hits=best,
            **{"solo_"+r:f[-1] for r,f in zip(ROLES,curves)}))
    return records

def evaluate(root,prior,prior11,prior14,out):
    cuts,selected=run_cal(root,prior,prior11,prior14,out)
    rows=[];eps=[];alerts=[];diag=[];trans=[];head_audit=[];frontier=[]
    for seed in TEST:
        d,p=V.read(root,seed)
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        vv=variants(p)
        for model in ("role_frozen","pooled","specialist"):
            frontier.extend(role_frontier(d,vv[model][BEHAVIOR],seed,model))
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for n,c in cuts.items():
            model=selected if n=="selected" else n
            pp,cc=operational(d,vv,model,c)
            if model in SPLIT:R.exact_equivalence(d,vv[model],c,SPLIT[model])
            m,e,a=T.measure(d,pp,cc,n,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a);diag.extend(E.diagnostics(d,pp,cc,e,n,seed))
            normal=d.episode.lt(0).to_numpy();raw,false=D.budget_counts(d,pp,cc)
            for h,x in pp.items():
                for role in ROLES:
                    mask=d.role.eq(role).to_numpy()
                    threshold=c[h+"@"+role] if model in SPLIT and h in SPLIT[model] else c[h]
                    head_audit.append(dict(seed=seed,model=n,head=h,role=role,raw_head=int((normal&mask&(np.asarray(x,float)>cc[h])).sum()),raw_union=len(raw),
                        false_head=sum(k==h and mask[i] for i,k in false),threshold=float(threshold),score_max=float(np.max(x[mask])) if mask.any() else np.nan))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    f=pd.DataFrame(frontier);f.to_csv(out/"role_frontier.csv",index=False)
    fa=f.groupby(["model","raw_budget"])[["episodes","shared_hits","role_hits"]].sum().reset_index()
    print("ROLE_FRONTIER\n",fa.to_string(index=False),flush=True)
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
    pairs=[H.paired(e,"specialist","pooled"),H.paired(e,"specialist","role_frozen"),H.paired(e,"role_frozen","joint_frozen")]+[H.paired(e,"selected",b) for b in ("local_recal","v14_frozen")]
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
    p.add_argument("--output",type=Path,required=True);p.add_argument("--seed",type=int);p.add_argument("--arm",choices=ARMS)
    for n in ("frozen","models","prior","prior11","prior14","focusmodels","hard"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":fit(a.root,a.output,a.arm,a.hard)
    elif a.mode=="score":score(a.root,a.seed,a.frozen,a.models,a.prior,a.focusmodels,a.output)
    else:evaluate(a.root,a.prior,a.prior11,a.prior14,a.output)
if __name__=="__main__":main()
