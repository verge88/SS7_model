"""Learning curves on nested TRAIN subsets of v0.34; retrospective analysis.

Fixed eight CAL worlds and one TEST world per repetition. Same feature
construction, training weights, estimators and alert policy as v0.34.
The endpoint (8 worlds) is read from the completed experiment, not fabricated.
"""
import argparse,json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from . import expanded_multiseed as E
from . import ml_baseline_benchmark as B
from . import hybrid_cascade_benchmark as C
from . import rolecut_development as R

SIZES=(2,4,6,8)
NAMES=("Random Forest","Cascade","HGB (no peer)","HGB + KIE","Hybrid HGB-KIE")
GROUPS=("classic","hgb")
PHASES=E.CAL_PHASES+("test",)

def prepare(root,run,size):
    xx=[];yy=[];ww=[];cols=None
    for phase in E.TRAIN_PHASES[:size]:
        d,x,c=E.load(root,run,phase)
        if cols is None:cols=c
        assert cols==c
        ix,y,w=E.sample(d,E.seed_for(run,phase),normal=2500)
        xx.append(x[ix]);yy.append(y);ww.append(w)
        del d,x
    x=np.concatenate(xx);y=np.concatenate(yy);w=np.concatenate(ww)
    im=SimpleImputer(strategy="median",keep_empty_features=True).fit(x)
    return cols,im,im.transform(x).astype(np.float32,copy=False),y,w

def fit(root,run,size,group,out):
    c,im,x,y,w=prepare(root,run,size)
    seed=68000+run;binary=(y>0).astype(int);comp=(y==B.LABELS.index("compromise")).astype(int)
    est={};si=[c.index(k) for k in C.article_subset(c)];ki=[c.index(k) for k in C.specialist(c)]
    pi=[c.index(k) for k in B.columns_for(c,"hgb_report_only")]
    if group=="classic":
        est["rf"]=E.fit_est(E.rf(seed),x,binary,w)
        est["cascade_gb"]=E.fit_est(E.gb(seed+1),x[:,si],comp,w)
        est["cascade_rf"]=E.fit_est(E.rf(seed+1),x[:,si],comp,w)
    else:
        est["hgb"]=E.fit_est(E.hgb(seed),x,y,w)
        est["no_peer"]=E.fit_est(E.hgb(seed),x[:,pi],y,w)
        for role in R.ROLES:
            ix=np.flatnonzero(x[:,c.index("role_"+role)]==1)
            assert len(np.unique(comp[ix]))==2
            est["role_"+role]=E.fit_est(E.hgb(seed+1),x[ix][:,ki],comp[ix],w[ix])
    joblib.dump(dict(cols=c,im=im,est=est,si=si,ki=ki,pi=pi,rows=len(y)),out/"model.joblib",compress=2)
    print("FIT",run,size,group,len(y),flush=True)

def prob(model,a):
    return np.concatenate([model.predict_proba(a[i:i+4096]) for i in range(0,len(a),4096)])

def predict(d,x,classic,hgb):
    assert classic["cols"]==hgb["cols"] and classic["rows"]==hgb["rows"]
    x=classic["im"].transform(x).astype(np.float32,copy=False)
    a=classic["est"];b=hgb["est"]
    s1=prob(a["rf"],x)[:,1].astype(float)
    si=classic["si"]
    s2=.5*(prob(a["cascade_gb"],x[:,si])[:,1]+prob(a["cascade_rf"],x[:,si])[:,1])
    def multi(p):
        return {h:p[:,i].astype(float) for i,h in enumerate(B.LABELS) if i}
    main=multi(prob(b["hgb"],x))
    peer=multi(prob(b["no_peer"],x[:,hgb["pi"]]))
    sp=np.zeros(len(d));fresh=d.kie_received.eq(1).to_numpy()&d.kie_age.eq(0).to_numpy()
    for role in R.ROLES:
        ix=np.flatnonzero(d.role.eq(role).to_numpy()&fresh)
        if len(ix):sp[ix]=prob(b["role_"+role],x[ix][:,hgb["ki"]])[:,1]
    result={"Random Forest":{"all":s1},"Cascade":{"all":s1,"compromise":s2.astype(float)},
            "HGB (no peer)":peer,"HGB + KIE":main,
            "Hybrid HGB-KIE":dict(main,compromise_behavior=sp)}
    assert all(np.isfinite(v).all() for p in result.values() for v in p.values())
    return result

def score(root,models,run,size,chunk,out):
    a=joblib.load(models/f"lc-fit-{run}-{size}-classic"/"model.joblib")
    b=joblib.load(models/f"lc-fit-{run}-{size}-hgb"/"model.joblib")
    for phase in PHASES[3*chunk:3*chunk+3]:
        d,x,c=E.load(root,run,phase);assert c==a["cols"]
        p=predict(d,x,a,b);del x
        q=out/phase;q.mkdir()
        d.to_pickle(q/"meta.pkl")
        np.savez_compressed(q/"scores.npz",**{n+"::"+h:z for n,v in p.items() for h,z in v.items()})
        print("SCORED",run,size,phase,len(d),flush=True)
    (out/"rows.json").write_text(json.dumps(a["rows"]))

def read(root,run,size,phase):
    q=root/f"lc-score-{run}-{size}-{PHASES.index(phase)//3}"/phase
    d=pd.read_pickle(q/"meta.pkl");assert d.seed.nunique()==1 and int(d.seed.iloc[0])==E.seed_for(run,phase)
    p={}
    with np.load(q/"scores.npz",allow_pickle=False) as z:
        for k in z.files:
            n,h=k.split("::");p.setdefault(n,{})[h]=z[k]
    return d,p

def evaluate(root,run,size,out):
    cal=[read(root,run,size,k) for k in E.CAL_PHASES]
    ds=[d for d,p in cal];ps=[p for d,p in cal];del cal
    cuts={}
    for n in NAMES:
        base=cuts["HGB + KIE"] if n=="Hybrid HGB-KIE" else cuts["Random Forest"] if n=="Cascade" else None
        cuts[n]=E.calibrate(ds,[p[n] for p in ps],n,base)
    del ds,ps
    (out/"cuts.json").write_text(json.dumps(dict(run=run,train_worlds=size,thresholds=cuts,
        train_seeds=[E.seed_for(run,p) for p in E.TRAIN_PHASES[:size]],
        cal_seeds=[E.seed_for(run,p) for p in E.CAL_PHASES],test_seed=E.seed_for(run,"test")),indent=2))
    d,p=read(root,run,size,"test")
    rows=[]
    for n in NAMES:
        r,_,_=E.measure(d,p[n],cuts[n],n,run)
        r.update(train_worlds=size,train_hours=24*size,train_rows=json.loads((root/f"lc-score-{run}-{size}-0"/"rows.json").read_text()))
        rows.append(r);print("TEST",run,size,n,r["episode_recall"],r["f1"],r["budget_ok"],flush=True)
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)

def main():
    a=argparse.ArgumentParser()
    a.add_argument("command",choices=("fit","score","evaluate"));a.add_argument("--root",type=Path,required=True)
    a.add_argument("--models",type=Path);a.add_argument("--output",type=Path,required=True)
    a.add_argument("--run",type=int,choices=E.RUNS,required=True);a.add_argument("--size",type=int,choices=SIZES[:-1],required=True)
    a.add_argument("--group",choices=GROUPS);a.add_argument("--chunk",type=int,choices=(0,1,2))
    a=a.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.command=="fit":fit(a.root,a.run,a.size,a.group,a.output)
    elif a.command=="score":score(a.root,a.models,a.run,a.size,a.chunk,a.output)
    else:evaluate(a.root,a.run,a.size,a.output)
if __name__=="__main__":main()
