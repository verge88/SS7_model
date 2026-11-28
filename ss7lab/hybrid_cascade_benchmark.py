"""v0.32: test a simpler common-TRAIN hybrid and article-style cascade.

No simulator or KIE changes. The article-style cascade is a structural
analogue on current observable features, not a reconstruction of its 50 fields.
The common-TRAIN hybrid uses precisely the archived v0.31 sample rows.
"""
import argparse,json,time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
from sklearn.impute import SimpleImputer
from . import ml_baseline_benchmark as B
from . import irsf_development as Q
from . import detectors as D
from . import normalized_development as N
from . import joint_development as J
from . import rolecut_development as R
from . import temporal_development as T
from . import hybrid_development as H

TRAIN=B.TRAIN
CAL=tuple(range(62101,62109))
TEST=tuple(range(62201,62209))
assert len(set(TRAIN+CAL+TEST))==24
assert not set(CAL+TEST)&set(B.CAL+B.TEST+Q.CAL+Q.TEST)
ARMS=("hgb_kie","hgb_irsf_role","hgb_no_proc","hybrid_historical",
      "hybrid_matched","article_rf","article_cascade","hmc_fixed")
FIT=("hgb_no_proc","matched","article")
SPLIT={"hgb_irsf_role":("irsf",),"hybrid_historical":("compromise_behavior",),
       "hybrid_matched":("compromise_behavior",),"hmc_fixed":Q.SPLIT}
RAW_CAL=B.RAW_CAL
NOTICE_CAL=B.NOTICE_CAL

def no_proc(c):
    return [k for k in c if "proc_" not in k and not k.startswith("processor_")]

def specialist(c):
    # Report behavior only, excludes peer/zone evidence and KIE transport.
    return [k for k in c if k.startswith(("reported_","norm_reported_","role_"))
            and "_context_" not in k and not k.endswith(("_z10","_z60","_peerdelta"))]

def article_subset(c):
    # Article section 4.5: control interaction, temporal statistics,
    # zone deviations. Current schema has no exact 21-feature mapping.
    return [k for k in c if k.startswith(("kie_","zone_","peer_","role_","norm_reported_"))
            or k.endswith(("_z10","_z60")) or "proc_" in k]

def train_data(root):
    xx=[];yy=[];ww=[];cols=None
    for s in TRAIN:
        p=root/f"benchmark-sample-{s}"
        info=json.loads((p/"columns.json").read_text());c=info["full"]
        assert info["seed"]==s and tuple(info["labels"])==B.LABELS
        if cols is None:cols=c
        assert cols==c
        with np.load(p/"sample.npz",allow_pickle=False) as a:
            xx.append(a["x"]);yy.append(a["y"]);ww.append(a["w"])
    assert not set(cols)&Q.META and not any(k.startswith(Q.FORBIDDEN) for k in cols)
    return cols,np.concatenate(xx),np.concatenate(yy),np.concatenate(ww)

def hgb():
    return HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=40,
        l2_regularization=9,learning_rate=.07,early_stopping=False,random_state=61000)

def rf():
    return RandomForestClassifier(n_estimators=100,max_depth=16,min_samples_leaf=10,n_jobs=2,random_state=61000)

def balance(y,w):
    w=np.asarray(w,float).copy()
    for k in np.unique(y):
        mask=y==k;w[mask]*=len(y)/(len(np.unique(y))*w[mask].sum())
    return w

def fit_one(x,y,w,c,model):
    im=SimpleImputer(strategy="median",keep_empty_features=True)
    a=im.fit_transform(x)
    model.fit(a,y,sample_weight=balance(y,w))
    return dict(columns=c,imputer=im,model=model)

def fit(root,arm,out):
    start=time.perf_counter();c,x,y,w=train_data(root)
    def sub(k,ix=None):
        a=x[:,[c.index(j) for j in k]]
        return a if ix is None else a[ix]
    comp=(y==B.LABELS.index("compromise")).astype(int)
    if arm=="hgb_no_proc":
        k=no_proc(c);models={"main":fit_one(sub(k),y,w,k,hgb())}
        models["main"].update(arm="hgb_no_proc",scaler=None,weights=None)
    elif arm=="matched":
        k=specialist(c);models={}
        for role in R.ROLES:
            ix=np.flatnonzero(x[:,c.index("role_"+role)]==1)
            assert len(np.unique(comp[ix]))==2
            models[role]=fit_one(sub(k,ix),comp[ix],w[ix],k,hgb())
    elif arm=="article":
        k=article_subset(c);assert k
        models={"general":fit_one(x,(y>0).astype(int),w,c,rf()),
                "gb":fit_one(sub(k),comp,w,k,hgb()),
                "rf":fit_one(sub(k),comp,w,k,rf())}
    else:raise ValueError(arm)
    joblib.dump(models,out/"models.joblib",compress=2)
    (out/"training.json").write_text(json.dumps(dict(arm=arm,train=TRAIN,rows=len(y),features={k:v["columns"] for k,v in models.items()},seconds=time.perf_counter()-start)))
    print("FIT",arm,len(y),flush=True)

def binary(d,m):
    x=B.array(d,m["columns"]);est=m["model"]
    assert list(est.classes_)==[0,1]
    return np.concatenate([est.predict_proba(m["imputer"].transform(x[i:i+4096]))[:,1]
                           for i in range(0,len(d),4096)]).astype(np.float64)

def role_score(d,m):
    out=np.zeros(len(d),float)
    fresh=d.kie_received.eq(1).to_numpy()&d.kie_age.eq(0).to_numpy()
    for role in R.ROLES:
        ix=np.flatnonzero(d.role.eq(role).to_numpy()&fresh)
        if len(ix):out[ix]=binary(d.iloc[ix],m[role])
    return out

def score(root,seed,models,base,out):
    d=Q.load(root,seed);meta=pd.read_pickle(out/"meta.pkl")
    assert d[N.META].equals(meta)
    hgb_model=joblib.load(base/"model.joblib")
    h=B.predict(d,hgb_model)
    np.savez_compressed(out/"hgb.npz",**h)
    a=joblib.load(models/"hybrid-fit-hgb_no_proc"/"models.joblib")
    np.savez_compressed(out/"no_proc.npz",**B.predict(d,a["main"]))
    a=joblib.load(models/"hybrid-fit-matched"/"models.joblib")
    matched=role_score(d,a)
    a=joblib.load(models/"hybrid-fit-article"/"models.joblib")
    general=binary(d,a["general"])
    comp=.5*(binary(d,a["gb"])+binary(d,a["rf"]))
    assert all(np.isfinite(v).all() for v in (matched,general,comp))
    np.savez_compressed(out/"special.npz",matched=matched,general=general,article_comp=comp)
    print("SCORED",seed,len(d),flush=True)

def variants(h,np_,sp,old,prior):
    # Ordinary multiclass scores are unchanged by adding a specialist.
    return {"hgb_kie":h,"hgb_irsf_role":h,"hgb_no_proc":np_,
        "hybrid_historical":dict(h,compromise_behavior=old["irsf29:proc_behavior"]),
        "hybrid_matched":dict(h,compromise_behavior=sp["matched"]),
        "article_rf":{"all":sp["general"]},
        "article_cascade":{"all":sp["general"],"compromise":sp["article_comp"]},
        "hmc_fixed":Q.variants(old)[prior["selected"]]}

def read(root,s,arm,prior):
    p=root/f"score-{s}";d=pd.read_pickle(p/"meta.pkl")
    assert d.seed.nunique()==1 and int(d.seed.iloc[0])==s
    def load(n):
        with np.load(p/n,allow_pickle=False) as z:return {k:z[k] for k in z.files}
    return d,variants(load("hgb.npz"),load("no_proc.npz"),load("special.npz"),load("scores.npz"),prior)[arm]

def operational(d,p,c,arm):
    if arm in SPLIT:
        R.exact_equivalence(d,p,c,SPLIT[arm]);return R.collapse(d,p,c,SPLIT[arm])
    return p,c

def anchors_for(arm,ps,old):
    if not arm.startswith("hybrid") and arm not in ("hgb_kie","hgb_irsf_role"):return []
    c=R.expand_cuts(old,SPLIT.get(arm,()))
    for h in ps[0]:
        if h not in c:c[h]=max(float(np.max(p[h])) for p in ps)
    assert set(c)==set(ps[0])
    return [c]

def evaluate(root,arm,prior_path,base_path,out):
    prior=json.loads((prior_path/"selection.json").read_text())
    base=json.loads((base_path/"selection.json").read_text())
    assert tuple(base["cal"])==B.CAL and tuple(base["test"])==B.TEST
    cal=[read(root,s,arm,prior) for s in CAL]
    frames=[d for d,p in cal];raw=[p for d,p in cal];del cal
    if arm=="hmc_fixed":c=prior["cuts"]["selected"];log=[]
    else:
        ps=[R.expand(d,p,SPLIT[arm]) for d,p in zip(frames,raw)] if arm in SPLIT else raw
        J.RAW_CAL,J.NOTICE_CAL,J.MIN_CLASS=RAW_CAL,NOTICE_CAL,.90
        c,_,log=J.choose(frames,ps,anchors_for(arm,ps,base["cuts"]))
    calrows=[];rows=[];eps=[];alerts=[]
    for d,p in zip(frames,raw):
        pp,cc=operational(d,p,c,arm)
        m,e,_=T.measure(d,pp,cc,arm,int(d.seed.iloc[0]));calrows.append(m)
        if arm!="hmc_fixed":assert D.feasible([d],[pp],cc,RAW_CAL,NOTICE_CAL)
    del frames,raw
    (out/"selection.json").write_text(json.dumps(dict(arm=arm,train=TRAIN,cal=CAL,test=TEST,
        cuts=c,raw_cal=RAW_CAL,notice_cal=NOTICE_CAL,search=log),indent=2))
    for seed in TEST:
        d,p=read(root,seed,arm,prior);pp,cc=operational(d,p,c,arm)
        m,e,a=T.measure(d,pp,cc,arm,seed)
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text());m["profile"]=tr["profile"]
        for q in e:q["profile"]=tr["profile"]
        rows.append(m);eps.extend(e);alerts.extend(a)
        print("TEST",seed,arm,m["recall"],m["raw_day"],m["notice_day"],m["budget_ok"],flush=True)
    for n,z in (("calibration",calrows),("metrics",rows),("episodes",eps),("alerts",alerts)):
        pd.DataFrame(z).to_csv(out/(n+".csv"),index=False)

def aggregate(root,out):
    m=pd.concat([pd.read_csv(root/f"hybrid-eval-{a}"/"metrics.csv") for a in ARMS],ignore_index=True)
    e=pd.concat([pd.read_csv(root/f"hybrid-eval-{a}"/"episodes.csv") for a in ARMS],ignore_index=True)
    cal=pd.concat([pd.read_csv(root/f"hybrid-eval-{a}"/"calibration.csv") for a in ARMS],ignore_index=True)
    assert len(m)==len(ARMS)*len(TEST) and not e.duplicated(["model","seed","episode"]).any()
    ref=e[e.model.eq("hgb_kie")][["seed","episode","attack"]].reset_index(drop=True)
    for a in ARMS:assert e[e.model.eq(a)][["seed","episode","attack"]].reset_index(drop=True).equals(ref)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
        recall=("recall","mean"),fpr=("fpr","mean"),auc=("auc","mean"),ap=("ap","mean"),raw_day=("raw_day","mean"),
        worst_raw=("raw_day","max"),notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),
        recall=("detected","mean"),typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack.eq("compromise")].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    pairs=[H.paired(e,a,"hgb_kie") for a in ARMS if a!="hgb_kie"]
    pairs.append(H.paired(e,"article_cascade","article_rf"))
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    for n,z in (("summary",summary),("metrics",m),("episodes",e),("calibration",cal),("by_attack",by),("compromise",comp),
        ("paired",pd.DataFrame(pairs)),("budget_failures",m[m.budget_ok.eq(0)])):
        z.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("fit","score","evaluate","aggregate"))
    p.add_argument("--root",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int);p.add_argument("--arm",choices=FIT+ARMS)
    p.add_argument("--models",type=Path);p.add_argument("--base",type=Path);p.add_argument("--prior",type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.command=="fit":fit(a.root,a.arm,a.output)
    elif a.command=="score":score(a.root,a.seed,a.models,a.base,a.output)
    elif a.command=="evaluate":evaluate(a.root,a.arm,a.prior,a.base,a.output)
    else:aggregate(a.root,a.output)
if __name__=="__main__":main()
