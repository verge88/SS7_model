"""v0.4: class-specific temporal fusion, independent calibration and test.

No changes to the simulator, reports, labels, or the trained v0.2/v0.3 models.
The old test results motivated the candidate family, never threshold fitting.
"""
import argparse,json,math,itertools
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score,average_precision_score
from . import detectors as D
from . import temporal_development as T

CAL=(34101,34102,34103,34104)
TEST=(34201,34202,34203,34204)
assert len(set(D.TRAIN+D.CAL+D.TEST+T.TEST+CAL+TEST))==len(D.TRAIN+D.CAL+D.TEST+T.TEST+CAL+TEST)
HEADS=("sms_interception","location_tracking","signalling_dos","irsf","compromise","compromise_behavior")
CANDIDATES=("hybrid_raw","hybrid_behavior3","hybrid_behavior7","hybrid_behavior15")
# Allocations are fixed before the new calibration and test sets are generated.
ALLOCATIONS=((1/6,)*6,(.15,.15,.15,.15,.10,.30),(.15,.15,.15,.15,.05,.35),
             (.15,.10,.25,.15,.10,.25),(.20,.10,.20,.20,.10,.20))

def smooth(d,p,w):
    """Causal mean log odds; do not join different nodes or separated epochs."""
    p=np.asarray(p,dtype=np.float64)
    assert np.isfinite(p).all()
    if w==1:return p.copy()
    x=np.clip(p,1e-8,1-1e-8)
    z=pd.Series(np.log(x/(1-x)),index=d.index)
    g=D.groups(d)
    m=z.groupby(g,sort=False).transform(lambda s:s.rolling(w,min_periods=1).mean()).to_numpy()
    return 1/(1+np.exp(-m))

def scores(d,frozen,temporal):
    a=D.score(d,frozen["hierarchy_consensus_special"])
    b={k:T.predict(d,m) for k,m in temporal.items()}
    hybrid={k:(a[k] if k in ("signalling_dos","compromise") else b[k]) for k in HEADS}
    out={"local_rf":D.score(d,frozen["local_rf"]),
         "consensus_frozen":a,
         "consensus_behavior":dict(a,compromise_behavior=b["compromise_behavior"]),
         "temporal_behavior":{k:(a[k] if k=="compromise" else b[k]) for k in HEADS},
         "hybrid_raw":hybrid}
    for w in (3,7,15):
        out["hybrid_behavior"+str(w)]=dict(hybrid,compromise_behavior=smooth(d,b["compromise_behavior"],w))
    for k in CANDIDATES:assert tuple(out[k])==HEADS
    return out

def cal_result(frames,ss,cuts,name):
    metrics=[];eps=[]
    for d,p in zip(frames,ss):
        m,e,_=T.measure(d,p,cuts,name,int(d.seed.iloc[0]));metrics.append(m);eps.extend(e)
    e=pd.DataFrame(eps);by=e.groupby("attack").detected.mean()
    c=e[(e.attack=="compromise")&(e["mode"]=="truthful")]
    return dict(recall=float(e.detected.mean()),macro=float(by.mean()),
                worst=float(by.min()),truthful=float(c.detected.mean()),
                worst_raw=float(max(x["raw_day"] for x in metrics)),
                worst_notice=float(max(x["notice_day"] for x in metrics)),
                feasible=bool(all(x["budget_ok"] for x in metrics)))

def objective(r):
    # Primary total episode recall; tie-breakers avoid suppressing a class.
    return (r["recall"],r["macro"],r["worst"],r["truthful"],-r["worst_raw"],-r["worst_notice"])

def candidates(frames,ps):
    logs=[];best={};allcuts={}
    for name in CANDIDATES:
        ss=[p[name] for p in ps]
        for i,w in enumerate(ALLOCATIONS):
            cuts=D.calibrate(frames,ss,w);assert D.feasible(frames,ss,cuts)
            r=cal_result(frames,ss,cuts,name);assert r["feasible"]
            logs.append(dict(model=name,index=i,allocation=dict(zip(HEADS,w)),cuts=cuts,**r))
            val=objective(r)
            if name not in best or val>best[name][0]:
                best[name]=(val,i,r);allcuts[name]=cuts
        print("BEST_VARIANT",name,best[name],flush=True)
    chosen=max(CANDIDATES,key=lambda n:best[n][0])
    return chosen,allcuts,logs

def head_diagnostics(d,p,cuts,name,seed):
    rows=[];ids=d.episode.to_numpy();attack=d.attack.to_numpy()
    for h,x in p.items():
        cls="compromise" if h=="compromise_behavior" else h
        y=(ids>=0) if h=="all" else (attack==cls)
        if h=="compromise_behavior":y=y&(d["mode"].to_numpy()=="truthful")
        z=D.confirmation(d,x-cuts[h])
        eligible=[]
        for eid,g in d.loc[y].groupby("episode"):
            ix=g.index.to_numpy()
            eligible.append((bool((x[ix]>cuts[h]).any()),bool((z[ix[2:]]>0).any())))
        rows.append(dict(seed=seed,model=name,head=h,cut=cuts[h],auc=roc_auc_score(y,x),
            partial_auc=roc_auc_score(y,x,max_fpr=.001),ap=average_precision_score(y,x),
            episodes=len(eligible),threshold_crossed=sum(a for a,b in eligible),
            confirmed_before_cooldown=sum(b for a,b in eligible),
            false_windows=int(((ids<0)&(x>cuts[h])).sum())))
    return rows

def paired(e,a,b):
    v=e.groupby(["seed","model"]).detected.mean().unstack()
    delta=(v[a]-v[b]).to_numpy();rng=np.random.default_rng(34000)
    boot=rng.choice(delta,(10000,len(delta)),replace=True).mean(1)
    null=np.array([np.mean(delta*np.asarray(s)) for s in itertools.product((-1,1),repeat=len(delta))])
    return dict(a=a,b=b,delta=float(delta.mean()),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)),
                p_raw=float(np.mean(np.abs(null)>=abs(delta.mean())-1e-12)))

def evaluate(root,frozen_path,temporal_path,prior2,prior3,out):
    frozen=joblib.load(frozen_path/"models.joblib");temporal=joblib.load(temporal_path/"temporal.joblib")
    p2=json.loads((prior2/"thresholds.json").read_text());p3=json.loads((prior3/"thresholds.json").read_text())
    # Reference thresholds remain exactly frozen, even if they fail on new worlds.
    cuts={"local_rf":p2["local_rf"],"consensus_frozen":p2["hierarchy_consensus_special_allocated"],
          "consensus_behavior":p3["consensus_behavior"],"temporal_behavior":p3["temporal_behavior"]}
    cal=[];ps=[]
    for seed in CAL:
        d=T.load(root,seed);ps.append(scores(d,frozen,temporal))
        # Evaluation only needs episode metadata and chronological row identity.
        cal.append(d[["nid","t","episode","attack","role","mode","severity","seed"]].copy());del d
    chosen,allcuts,logs=candidates(cal,ps)
    cuts["hybrid_raw"]=allcuts["hybrid_raw"]
    cuts["hybrid_selected"]=allcuts[chosen]
    selection=dict(selected=chosen,cal=list(CAL),test=list(TEST),cuts=cuts)
    (out/"selection.json").write_text(json.dumps(selection,indent=2))
    (out/"calibration_search.json").write_text(json.dumps(logs,indent=2))
    for p in ps:p["hybrid_selected"]=p[chosen]
    calrows=[dict(model=n,**cal_result(cal,[p[n] for p in ps],c,n)) for n,c in cuts.items()]
    pd.DataFrame(calrows).to_csv(out/"calibration.csv",index=False)
    assert all(x["feasible"] for x in calrows if x["model"].startswith("hybrid"))
    print("SELECTED",chosen,flush=True)
    print("CALIBRATION\n",pd.DataFrame(calrows).to_string(index=False),flush=True)
    del cal,ps
    rows=[];eps=[];diag=[];alerts=[]
    # No test files read until model selection and threshold output are complete.
    for seed in TEST:
        d=T.load(root,seed);p=scores(d,frozen,temporal);p["hybrid_selected"]=p[chosen]
        for n,c in cuts.items():
            m,e,a=T.measure(d,p[n],c,n,seed);rows.append(m);eps.extend(e);alerts.extend(a)
            diag.extend(head_diagnostics(d,p[n],c,n,seed))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
        del d,p
    m=pd.DataFrame(rows);e=pd.DataFrame(eps)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
        recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
        notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    detail=e[e.attack=="compromise"].groupby(["model","role","mode","severity"]).detected.agg(["count","sum","mean"]).reset_index()
    diag=pd.DataFrame(diag);ds=diag.groupby(["model","head"]).agg(auc=("auc","mean"),partial_auc=("partial_auc","mean"),
        episodes=("episodes","sum"),crossed=("threshold_crossed","sum"),confirmed=("confirmed_before_cooldown","sum"),
        false_windows=("false_windows","sum")).reset_index()
    comparisons=[paired(e,"hybrid_selected",b) for b in ("local_rf","consensus_behavior","temporal_behavior","hybrid_raw")]
    last=0.
    for i,x in enumerate(sorted(comparisons,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(comparisons)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame([json.loads((root/f"world-{s}"/"transport.json").read_text()) for s in TEST])
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),("compromise",comp),
                ("compromise_detail",detail),("alerts",pd.DataFrame(alerts)),("head_diagnostics",diag),
                ("head_summary",ds),("paired",pd.DataFrame(comparisons)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nHEADS\n",ds.to_string(index=False),
          "\nPAIRED\n",pd.DataFrame(comparisons).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser()
    for name in ("root","frozen","temporal","prior2","prior3","output"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    evaluate(a.root,a.frozen,a.temporal,a.prior2,a.prior3,a.output)
if __name__=="__main__":main()
