"""Prespecified baseline benchmark; abstract defensive simulation only.

Common TRAIN worlds (v0.28), new CAL and TEST worlds, no test-set tuning.
Conventional multiclass baselines receive the same available KIE feature union;
local/report-only HGB isolates information access. Isolation Forest is untyped.
The fixed v0.29 control uses historical weights/cuts; a matched-CAL arm uses
the same search as the baselines. No simulator truth is used as input.
"""
import argparse,json,time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier,IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from . import detectors as D
from . import normalized_development as N
from . import irsf_development as Q
from . import joint_development as J
from . import rolecut_development as R
from . import temporal_development as T
from . import hybrid_development as H
from .simulator import CLASSES

TRAIN=Q.TRAIN
CAL=tuple(range(61101,61109))
TEST=tuple(range(61201,61209))
assert len(set(TRAIN+CAL+TEST))==24
assert not set(CAL+TEST)&set(Q.CAL+Q.TEST+Q.P.CAL+Q.P.TEST)
LABELS=("normal",)+CLASSES
BASE=("logistic","rf","svm_rbf_approx","isolation_forest","xgboost","catboost","hgb_kie","hgb_local","hgb_report_only","lstm")
ALL=BASE+("hmc_fixed","hmc_matched_cal")
LAGS=4
RAW_CAL=Q.RAW_CAL
NOTICE_CAL=Q.NOTICE_CAL

def full_columns(d):
    c=list(dict.fromkeys(Q.columns(d,"context")+Q.P.columns(d,"proc")))
    assert c and not set(c)&Q.META
    assert not any(x.startswith(Q.FORBIDDEN) for x in c)
    return c

def local_columns(d):
    c=N.cols(d,"local_extended")
    assert not any(x.startswith(("reported_","peer_","kie_","zone_","tap_")) for x in c)
    return c

def columns_for(c,arm):
    if arm=="hgb_report_only":
        return [v for v in c if not v.startswith(("peer_","zone_")) and not v.endswith("_peerdelta")]
    return c

def array(d,c):
    x=d[c].to_numpy(dtype=np.float32,copy=True)
    x[~np.isfinite(x)]=np.nan
    return x

def lag_indices(d,ix):
    g=D.groups(d).to_numpy()
    idx=np.maximum(ix[:,None]-np.arange(LAGS-1,-1,-1)[None,:],0)
    # Pad the beginning of each contiguous node sequence with its first row.
    for j in range(LAGS-2,-1,-1):
        bad=g[idx[:,j]]!=g[ix]
        idx[bad,j]=idx[bad,j+1]
    return idx

def sample(root,seed,out):
    d=Q.load(root,seed);c=full_columns(d);meta=d[N.META].copy()
    y=np.asarray([LABELS.index(a) if e>=0 else 0 for a,e in zip(d.attack,d.episode)],int)
    pos=np.flatnonzero(y>0);neg=np.flatnonzero(y==0)
    rng=np.random.default_rng(seed)
    ix=np.union1d(pos,rng.choice(neg,min(5000,len(neg)),replace=False))
    z=y[ix];q=d.iloc[ix]
    w=np.ones(len(ix),float)
    count=q.loc[z>0,"episode"].value_counts()
    w[z>0]=1/q.loc[z>0,"episode"].map(count).to_numpy()
    for k in range(len(LABELS)):
        assert (z==k).any()
        w[z==k]*=len(w)/(len(LABELS)*w[z==k].sum())
    x=array(d,c)
    np.savez_compressed(out/"sequence.npz",seq=x[lag_indices(d,ix)])
    x=x[ix];del d
    local=N.load(root,seed,True);assert local[N.META].equals(meta)
    lc=local_columns(local);lx=array(local.iloc[ix],lc)
    np.savez_compressed(out/"sample.npz",x=x,local=lx,y=z,w=w)
    (out/"columns.json").write_text(json.dumps(dict(full=c,local=lc,seed=seed,labels=LABELS)))
    print("SAMPLE",seed,len(ix),len(c),len(lc),np.bincount(z),flush=True)

def fit(root,arm,out):
    xx=[];yy=[];ww=[];seq=[];cols=None;start=time.perf_counter()
    for seed in TRAIN:
        p=root/f"benchmark-sample-{seed}"
        info=json.loads((p/"columns.json").read_text())
        c=info["local" if arm=="hgb_local" else "full"]
        keep=columns_for(c,arm)
        if cols is None:cols=keep
        assert cols==keep
        with np.load(p/"sample.npz",allow_pickle=False) as a:
            x=a["local" if arm=="hgb_local" else "x"]
            if keep!=c:x=x[:,[c.index(k) for k in keep]]
            xx.append(x);yy.append(a["y"]);ww.append(a["w"])
        if arm=="lstm":
            with np.load(root/f"benchmark-sequence-{seed}"/"sequence.npz",allow_pickle=False) as a:seq.append(a["seq"])
    x=np.concatenate(xx);y=np.concatenate(yy);w=np.concatenate(ww);del xx,yy,ww
    imp=SimpleImputer(strategy="median",keep_empty_features=True)
    x=imp.fit_transform(x)
    scaler=None
    if arm in ("logistic","svm_rbf_approx","lstm"):
        scaler=StandardScaler();x=scaler.fit_transform(x).clip(-20,20)
    model=None;weights=None
    if arm=="logistic":
        model=LogisticRegression(C=1.,max_iter=400,random_state=61000)
    elif arm=="rf":
        model=RandomForestClassifier(n_estimators=100,max_depth=16,min_samples_leaf=10,n_jobs=2,random_state=61000)
    elif arm=="svm_rbf_approx":
        # Explicitly approximate RBF SVM: bounded kernel map avoids quadratic
        # exact-SVC inference over millions of operational windows.
        model=make_pipeline(Nystroem(kernel="rbf",gamma=1./x.shape[1],n_components=256,random_state=61000),
                            LinearSVC(C=1.,dual="auto",max_iter=4000,random_state=61000))
    elif arm=="isolation_forest":
        model=IsolationForest(n_estimators=120,max_samples=512,n_jobs=2,random_state=61000)
        model.fit(x[y==0])
    elif arm=="xgboost":
        from xgboost import XGBClassifier
        model=XGBClassifier(n_estimators=100,max_depth=5,learning_rate=.07,reg_lambda=9,
             tree_method="hist",objective="multi:softprob",num_class=len(LABELS),n_jobs=2,random_state=61000)
    elif arm=="catboost":
        from catboost import CatBoostClassifier
        model=CatBoostClassifier(iterations=100,depth=5,learning_rate=.07,l2_leaf_reg=9,
             loss_function="MultiClass",thread_count=2,random_seed=61000,verbose=False,allow_writing_files=False)
    elif arm.startswith("hgb"):
        model=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=40,
             l2_regularization=9,learning_rate=.07,early_stopping=False,random_state=61000)
    elif arm=="lstm":
        import torch
        from torch import nn
        torch.manual_seed(61000);torch.set_num_threads(2)
        a=np.concatenate(seq);del seq
        a=scaler.transform(imp.transform(a.reshape(-1,len(cols)))).clip(-20,20).reshape(-1,LAGS,len(cols))
        a=torch.from_numpy(a.astype(np.float32,copy=False));yt=torch.from_numpy(y.astype(np.int64));wt=torch.from_numpy(w.astype(np.float32))
        core=nn.LSTM(len(cols),32,batch_first=True);head=nn.Linear(32,len(LABELS))
        opt=torch.optim.AdamW(list(core.parameters())+list(head.parameters()),lr=.002,weight_decay=.01)
        for epoch in range(10):
            for ix in torch.randperm(len(y)).split(256):
                opt.zero_grad()
                logits=head(core(a[ix])[0][:,-1])
                loss=(nn.functional.cross_entropy(logits,yt[ix],reduction="none")*wt[ix]).mean()
                loss.backward();nn.utils.clip_grad_norm_(list(core.parameters())+list(head.parameters()),5.);opt.step()
            print("LSTM_EPOCH",epoch,float(loss.detach()),flush=True)
        weights={k:v.detach().numpy().copy() for k,v in core.state_dict().items()}
        weights.update({"out_weight":head.weight.detach().numpy().copy(),"out_bias":head.bias.detach().numpy().copy()})
        with torch.no_grad():
            expected=torch.softmax(head(core(a[:32])[0][:,-1]),dim=1).numpy()
        assert np.allclose(lstm_predict(a[:32].numpy(),weights),expected,atol=2e-5)
    else:raise ValueError(arm)
    if arm not in ("isolation_forest","lstm"):
        if arm=="svm_rbf_approx":model.fit(x,y,linearsvc__sample_weight=w)
        else:model.fit(x,y,sample_weight=w)
    joblib.dump(dict(arm=arm,columns=cols,imputer=imp,scaler=scaler,model=model,weights=weights),out/"model.joblib",compress=2)
    (out/"training.json").write_text(json.dumps(dict(arm=arm,train=TRAIN,rows=len(y),features=len(cols),
        counts=np.bincount(y).tolist(),fit_seconds=time.perf_counter()-start,labels=LABELS)))
    print("FIT",arm,len(y),len(cols),flush=True)

def lstm_predict(x,w):
    # Identical PyTorch gate order (i,f,g,o). NumPy inference avoids installing
    # a training framework in every world-scoring job.
    h=np.zeros((len(x),32),np.float32);c=h.copy()
    sigmoid=lambda v:1./(1.+np.exp(-np.clip(v,-40,40)))
    for t in range(x.shape[1]):
        z=x[:,t]@w["weight_ih_l0"].T+h@w["weight_hh_l0"].T+w["bias_ih_l0"]+w["bias_hh_l0"]
        i,f,g,o=np.split(z,4,axis=1)
        c=sigmoid(f)*c+sigmoid(i)*np.tanh(g);h=sigmoid(o)*np.tanh(c)
    z=h@w["out_weight"].T+w["out_bias"];z=np.exp(z-z.max(axis=1,keepdims=True))
    return z/z.sum(axis=1,keepdims=True)

def predict(d,b):
    arm=b["arm"];x=array(d,b["columns"]);model=b["model"];out=[]
    for start in range(0,len(d),4096):
        ix=np.arange(start,min(start+4096,len(d)))
        if arm=="lstm":
            a=x[lag_indices(d,ix)]
            a=b["scaler"].transform(b["imputer"].transform(a.reshape(-1,x.shape[1]))).clip(-20,20).reshape(len(ix),LAGS,x.shape[1])
            z=lstm_predict(a.astype(np.float32,copy=False),b["weights"])
        else:
            a=b["imputer"].transform(x[ix])
            if b["scaler"] is not None:a=b["scaler"].transform(a).clip(-20,20)
            if arm=="isolation_forest":z=-model.decision_function(a)
            elif arm=="svm_rbf_approx":z=model.decision_function(a)
            else:z=model.predict_proba(a)
        out.append(z)
    p=np.concatenate(out);assert np.isfinite(p).all()
    if arm=="isolation_forest":return {"all":p.astype(np.float64)}
    if model is not None:assert list(model.classes_)==list(range(len(LABELS)))
    return {h:p[:,i].astype(np.float64) for i,h in enumerate(LABELS) if i}

def score(root,seed,models,out):
    meta=pd.read_pickle(out/"meta.pkl")
    local=N.load(root,seed,True);assert local[N.META].equals(meta)
    b=joblib.load(models/"benchmark-model-hgb_local"/"model.joblib")
    np.savez_compressed(out/"baseline-hgb_local.npz",**predict(local,b))
    del local,b
    d=Q.load(root,seed);assert d[N.META].equals(meta)
    for arm in BASE:
        if arm=="hgb_local":continue
        b=joblib.load(models/f"benchmark-model-{arm}"/"model.joblib")
        t=time.perf_counter()
        np.savez_compressed(out/f"baseline-{arm}.npz",**predict(d,b))
        print("SCORED",seed,arm,len(d),round(time.perf_counter()-t,2),flush=True)
        del b

def read(root,seed,arm,prior):
    p=root/f"score-{seed}";d=pd.read_pickle(p/"meta.pkl")
    assert int(d.seed.iloc[0])==seed and d.seed.nunique()==1
    if arm.startswith("hmc"):
        with np.load(p/"scores.npz",allow_pickle=False) as a:
            z=Q.variants({k:a[k] for k in a.files})[prior["selected"]]
    else:
        with np.load(p/f"baseline-{arm}.npz",allow_pickle=False) as a:z={k:a[k] for k in a.files}
    return d,z

def operational(d,p,c,arm):
    if arm.startswith("hmc"):
        R.exact_equivalence(d,p,c,Q.SPLIT)
        return R.collapse(d,p,c,Q.SPLIT)
    return p,c

def evaluate(root,arm,prior_path,out):
    prior=json.loads((prior_path/"selection.json").read_text())
    assert tuple(prior["cal"])==Q.CAL and tuple(prior["test"])==Q.TEST
    cal=[read(root,s,arm,prior) for s in CAL]
    frames=[d for d,p in cal];raw=[p for d,p in cal];del cal
    if arm=="hmc_fixed":
        c=prior["cuts"]["selected"];log=[]
    else:
        ps=[R.expand(d,p,Q.SPLIT) for d,p in zip(frames,raw)] if arm=="hmc_matched_cal" else raw
        J.RAW_CAL,J.NOTICE_CAL,J.MIN_CLASS=RAW_CAL,NOTICE_CAL,.90
        c,_,log=J.choose(frames,ps,[])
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
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        m["profile"]=tr["profile"]
        for q in e:q["profile"]=tr["profile"]
        rows.append(m);eps.extend(e);alerts.extend(a)
        print("TEST",seed,arm,m["recall"],m["raw_day"],m["notice_day"],m["budget_ok"],flush=True)
    for n,z in (("calibration",calrows),("metrics",rows),("episodes",eps),("alerts",alerts)):
        pd.DataFrame(z).to_csv(out/(n+".csv"),index=False)

def aggregate(root,out):
    m=pd.concat([pd.read_csv(root/f"benchmark-eval-{a}"/"metrics.csv") for a in ALL],ignore_index=True)
    e=pd.concat([pd.read_csv(root/f"benchmark-eval-{a}"/"episodes.csv") for a in ALL],ignore_index=True)
    cal=pd.concat([pd.read_csv(root/f"benchmark-eval-{a}"/"calibration.csv") for a in ALL],ignore_index=True)
    assert len(m)==len(ALL)*len(TEST)
    assert not e.duplicated(["model","seed","episode"]).any()
    ref=e[e.model.eq("hmc_fixed")][["seed","episode","attack"]].reset_index(drop=True)
    for a in ALL:
        z=e[e.model.eq(a)][["seed","episode","attack"]].reset_index(drop=True)
        assert z.equals(ref),a
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
        recall=("recall","mean"),fpr=("fpr","mean"),auc=("auc","mean"),ap=("ap","mean"),raw_day=("raw_day","mean"),
        worst_raw=("raw_day","max"),notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),
        recall=("detected","mean"),typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack.eq("compromise")].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    pairs=[H.paired(e,"hmc_fixed",a) for a in BASE]+[H.paired(e,"hmc_matched_cal",a) for a in BASE]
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
    p.add_argument("command",choices=("sample","fit","score","evaluate","aggregate"))
    p.add_argument("--root",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int);p.add_argument("--arm",choices=ALL)
    p.add_argument("--models",type=Path);p.add_argument("--prior",type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.command=="sample":sample(a.root,a.seed,a.output)
    elif a.command=="fit":fit(a.root,a.arm,a.output)
    elif a.command=="score":score(a.root,a.seed,a.models,a.output)
    elif a.command=="evaluate":evaluate(a.root,a.arm,a.prior,a.output)
    else:aggregate(a.root,a.output)

if __name__=="__main__":main()
