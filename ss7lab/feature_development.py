"""v0.26: hierarchical/temporal feature ablation for truthful compromise.

The v0.24 role specialists showed a structural blind spot for truthful SP/STP
episodes. This experiment changes representation only. The simulator, attack
mix, KIE transport, persistence/cooldown semantics and operational budgets are
unchanged. All candidate models are trained on the established 510xx TRAIN
worlds and evaluated on fresh 551xx CAL / 552xx TEST worlds.

Inference features are observable hierarchical reports only. No local hidden
features, tap/audit/exposure fields, labels, episode IDs, attack modes, severity,
or future values are admitted.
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

TRAIN=F.TRAIN
CAL=tuple(range(55101,55109))
TEST=tuple(range(55201,55209))
assert len(set(TRAIN+CAL+TEST))==24
assert not set(CAL+TEST)&set(F.CAL+F.TEST+N.TRAIN+N.CAL+N.TEST)
HEADS=N.HEADS
ROLES=V.ROLES
FOCUS=F.FOCUS
BEHAVIOR=F.BEHAVIOR
ARMS=("hier","temporal","context","full")
CANDIDATES=("v24",)+ARMS
SPLIT={n:(BEHAVIOR,) for n in CANDIDATES}
RAW_CAL=F.RAW_CAL
NOTICE_CAL=F.NOTICE_CAL

FORBIDDEN_PREFIX=("local_","norm_local_","tap_","audit","exposure")
META=set(N.META+["profile","uid","hard"])

def load(root,seed):
    """Add causal temporal summaries to the ordinary hierarchical view."""
    d=N.load(root,seed)
    return T.augment(d)

def feature_sets(d):
    base=F.columns(d)
    ncols=N.cols(d,BEHAVIOR)
    context=[x for x in ncols if "_context_" in x]
    hierarchy=[x for x in d if x.startswith(("peer_","kie_","zone_"))]
    temporal=[x for x in d if x.startswith("behavior_")]
    def unique(xs):
        q=list(dict.fromkeys(xs))
        assert q and not set(q)&META
        assert not any(x.startswith(FORBIDDEN_PREFIX) for x in q)
        return q
    return {
        "hier":unique(base+hierarchy),
        "temporal":unique(base+temporal),
        "context":unique(base+context),
        "full":unique(base+hierarchy+context+temporal),
    }

def columns(d,arm):
    c=feature_sets(d)[arm]
    assert set(F.columns(d))<=set(c)
    return c

def sample(d,seed,arm,hard_model):
    c=columns(d,arm)
    y=T.truth(d,BEHAVIOR).astype(bool)
    usable=T.usable(d,BEHAVIOR)
    fresh=d.kie_received.eq(1).to_numpy()&d.kie_age.eq(0).to_numpy()
    hard_score=T.predict(d,hard_model)
    items=[]
    for ri,role in enumerate(FOCUS):
        mask=usable&fresh&d.role.eq(role).to_numpy()
        pos=np.flatnonzero(mask&y)
        normal=np.flatnonzero(mask&~y&d.episode.lt(0).to_numpy())
        other=np.flatnonzero(mask&~y&d.episode.ge(0).to_numpy())
        assert len(pos) and len(normal)
        rng=np.random.default_rng(np.random.SeedSequence([seed,ri,260]))
        random=rng.choice(normal,min(6000,len(normal)),replace=False)
        hard=normal[np.argsort(-hard_score[normal],kind="stable")[:2000]]
        ix=np.unique(np.r_[pos,other,random,hard])
        q=d.iloc[ix]
        z=y[ix]
        w=np.ones(len(ix),float)
        # Equal positive episode mass prevents long episodes dominating.
        count=q.loc[z,"episode"].value_counts()
        w[z]=1/q.loc[z,"episode"].map(count).to_numpy()
        w[(~z)&np.isin(ix,hard)]*=3.
        # Equal class mass within every role/world before concatenation.
        w[z]*=.5/w[z].sum();w[~z]*=.5/w[~z].sum()
        x=q[c].to_numpy(np.float32,copy=True);x[~np.isfinite(x)]=np.nan
        items.append((role,x,z,w))
        print("SAMPLE",arm,seed,role,len(ix),int(z.sum()),len(hard),len(c),flush=True)
    return c,items

def fit(root,out,arm,hard_path):
    hard=joblib.load(hard_path/(BEHAVIOR+".joblib"))
    all_data={r:[] for r in FOCUS};cols=None
    for seed in TRAIN:
        d=load(root,seed);c,items=sample(d,seed,arm,hard)
        if cols is None:cols=c
        assert c==cols
        for role,x,y,w in items:all_data[role].append((x,y,w))
        del d,items
    models={}
    for role,q in all_data.items():
        x=np.concatenate([v[0] for v in q])
        y=np.concatenate([v[1] for v in q])
        w=np.concatenate([v[2] for v in q]);w*=len(w)/w.sum()
        # A little more capacity than v0.24, but still heavily regularized.
        m=HistGradientBoostingClassifier(
            max_iter=110,max_leaf_nodes=23,min_samples_leaf=30,
            l2_regularization=10,learning_rate=.055,
            early_stopping=False,random_state=55260)
        m.fit(x,y.astype(int),sample_weight=w)
        models[role]=(cols,m)
        print("FIT",arm,role,len(x),int(y.sum()),len(cols),flush=True)
    joblib.dump(models,out/(arm+".joblib"),compress=2)
    (out/"features.json").write_text(json.dumps(dict(
        arm=arm,train=TRAIN,features=cols,roles=FOCUS,
        estimator=dict(max_iter=110,max_leaf_nodes=23,min_samples_leaf=30,
                       l2_regularization=10,learning_rate=.055)),indent=2))

def load_models(modelroot,arm):
    return joblib.load(modelroot/("feature-"+arm)/(arm+".joblib"))

def score(root,seed,frozen,models,prior,baseline,featuremodels,out):
    V.save_scores(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed)
    q=load(root,seed);assert q[N.META].equals(d)
    p["feature:v24"]=F.replace_scores(
        q,p["frozen:"+BEHAVIOR],joblib.load(baseline/"specialist.joblib"))
    for arm in ARMS:
        p["feature:"+arm]=F.replace_scores(
            q,p["frozen:"+BEHAVIOR],load_models(featuremodels,arm))
    np.savez_compressed(out/"scores.npz",**p)
    print("FEATURE_SCORED",seed,len(d),flush=True)

def variants(p):
    raw={h:np.asarray(p["frozen:"+h],np.float64) for h in HEADS}
    out={"joint_frozen":raw,
         "normalized_frozen":raw,
         "v11_frozen":raw,
         "v14_frozen":raw,
         "v24":dict(raw,compromise_behavior=p["feature:v24"])}
    for arm in ARMS:
        out[arm]=dict(raw,compromise_behavior=p["feature:"+arm])
    return out

def operational(d,v,model,c):
    if model in SPLIT:return R.collapse(d,v[model],c,SPLIT[model])
    return v[model],c

def _disabled_anchors(expanded,anchors):
    aa=[R.expand_cuts(c,(BEHAVIOR,)) for c in anchors]
    for c in aa:
        for role in FOCUS:
            h=BEHAVIOR+"@"+role
            c[h]=max(float(np.max(p[h])) for p in expanded)
    return aa

def run_cal(root,prior,prior11,prior14,out):
    saved=json.loads((prior/"selection.json").read_text())["cuts"]
    v11=json.loads((prior11/"selection.json").read_text())["cuts"]
    v14=json.loads((prior14/"selection.json").read_text())["cuts"]
    cuts={"normalized_frozen":saved["selected"],
          "v11_frozen":v11["selected"],
          "v14_frozen":v14["selected"],
          "local_frozen":saved["local_extended"]}
    cal=[V.read(root,s) for s in CAL]
    frames=[d for d,p in cal];ps=[variants(p) for d,p in cal];del cal
    J.RAW_CAL,J.NOTICE_CAL=RAW_CAL,NOTICE_CAL
    logs={};results={}
    raw=[v["joint_frozen"] for v in ps]
    anchors=[cuts[x] for x in ("normalized_frozen","v11_frozen","v14_frozen")]
    cuts["joint_frozen"],results["joint_frozen"],logs["joint_frozen"]=J.choose(
        frames,raw,anchors)
    print("CAL_VARIANT","joint_frozen",results["joint_frozen"],flush=True)
    anchors.append(cuts["joint_frozen"])

    for name in CANDIDATES:
        orig=[v[name] for v in ps]
        expanded=[R.expand(d,p,(BEHAVIOR,)) for d,p in zip(frames,orig)]
        aa=_disabled_anchors(expanded,anchors)
        # v24 can seed other arms only for non-behavior heads; score spaces differ.
        if "v24" in cuts and name!="v24":
            q=R.expand_cuts(cuts["v24"],(BEHAVIOR,))
            for role in FOCUS:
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
        frames,[{"all":V.read(root,s)[1]["local"]} for s in CAL],"local_recal")
    for n in ("normalized_frozen","v11_frozen","v14_frozen"):
        c=cuts[n];r=S.result(frames,raw,c,n)
        r["total_raw"]=sum(len(D.budget_counts(d,p,c)[0])/D.duration(d)
                           for d,p in zip(frames,raw))
        if D.feasible(frames,raw,c,RAW_CAL,NOTICE_CAL):results[n]=r
    chosen=max(results,key=lambda n:J.quality(results[n]))
    cuts["selected"]=cuts[chosen]
    (out/"selection.json").write_text(json.dumps(dict(
        train=TRAIN,cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs,
        raw_cal=RAW_CAL,notice_cal=NOTICE_CAL,arms=ARMS),indent=2))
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
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for name in CANDIDATES:
            frontier.extend(F.role_frontier(d,vv[name][BEHAVIOR],seed,name))
        for n,c in cuts.items():
            model=selected if n=="selected" else n
            if model.startswith("local_"):
                pp={"all":p["local"]};cc=c
            else:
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
                    head_audit.append(dict(
                        seed=seed,model=n,head=h,role=role,
                        raw_head=int((normal&mask&(np.asarray(x,float)>cc[h])).sum()),
                        raw_union=len(rawc),false_head=sum(k==h and mask[i] for i,k in false),
                        threshold=float(cc[h]),score_max=float(np.max(x[mask])) if mask.any() else np.nan))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)

    f=pd.DataFrame(frontier);f.to_csv(out/"role_frontier.csv",index=False)
    print("ROLE_FRONTIER\n",f.groupby(["model","raw_budget"])[
        ["episodes","shared_hits","role_hits"]].sum().reset_index().to_string(index=False),flush=True)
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
    pairs=[H.paired(e,"selected","v24"),H.paired(e,"selected","joint_frozen"),
           H.paired(e,"selected","v14_frozen")]
    if selected in ARMS:
        for arm in ARMS:
            if arm!=selected:pairs.append(H.paired(e,selected,arm))
    # Holm correction over the fixed family printed for this experiment.
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),
                ("compromise_detail",comp),("alerts",pd.DataFrame(alerts)),
                ("diagnostics",dg),("truthful_misses",why),
                ("paired",pd.DataFrame(pairs)),("transport",trans)):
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
    for n in ("hard","frozen","models","prior","baseline","featuremodels",
              "prior11","prior14"):
        p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":fit(a.root,a.output,a.arm,a.hard)
    elif a.mode=="score":
        score(a.root,a.seed,a.frozen,a.models,a.prior,a.baseline,a.featuremodels,a.output)
    else:evaluate(a.root,a.prior,a.prior11,a.prior14,a.output)

if __name__=="__main__":main()
