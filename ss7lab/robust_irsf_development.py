"""v0.30: expanded, conservative calibration and fixed IRSF ensemble.

All classifiers and the v0.29 KIE/simulation are frozen. Reuse ONLY the
v0.29 calibration scores, add fresh calibration worlds and evaluate on
disjoint fresh test worlds. The prior v0.29 test set is never downloaded.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from . import irsf_development as Q
from . import detectors as D
from . import temporal_development as T
from . import tail_development as V
from . import sequential_development as S
from . import joint_development as J
from . import rolecut_development as R
from . import hybrid_development as H

TRAIN=Q.TRAIN
NEW_CAL=tuple(range(60101,60109))
CAL=Q.CAL+NEW_CAL
TEST=tuple(range(60201,60209))
assert len(set(TRAIN+CAL+TEST))==32
assert not set(CAL+TEST)&set(Q.TEST+Q.P.TEST)
SPLIT=Q.SPLIT
CANDIDATES=Q.CANDIDATES+("ensemble",)
RAW_CAL=8.
NOTICE_CAL=.9
CLASS_FLOOR=.90

def variants(p):
    v=Q.variants(p)
    v["ensemble"]=dict(v["proc"])
    v["ensemble"][Q.IRSF]=np.mean(
        np.stack([v[a][Q.IRSF] for a in Q.ARMS]),axis=0)
    return v

def run_cal(root,prior29,out):
    prior=json.loads((prior29/"selection.json").read_text())
    assert tuple(prior["cal"])==Q.CAL and tuple(prior["test"])==Q.TEST
    old_cuts=prior["cuts"]
    old_selected=prior["selected"]
    assert old_selected in Q.CANDIDATES
    cal=[V.read(root,s) for s in CAL]
    frames=[d for d,p in cal]
    vv=[variants(p) for d,p in cal]
    del cal
    cuts={};results={};logs={}
    old=(J.RAW_CAL,J.NOTICE_CAL,J.MIN_CLASS)
    try:
        J.RAW_CAL,J.NOTICE_CAL,J.MIN_CLASS=RAW_CAL,NOTICE_CAL,CLASS_FLOOR
        for arm in CANDIDATES:
            raw=[v[arm] for v in vv]
            ps=[R.expand(d,p,SPLIT) for d,p in zip(frames,raw)]
            anchors=[dict(old_cuts[arm])] if arm in Q.CANDIDATES else []
            if arm!="proc":
                anchors.append(Q.disabled_irsf_anchor(ps,cuts["proc"]))
            c,r,log=J.choose(frames,ps,anchors)
            collapsed=[];zero=None
            for d,p in zip(frames,raw):
                R.exact_equivalence(d,p,c,SPLIT)
                q,zero=R.collapse(d,p,c,SPLIT);collapsed.append(q)
            assert D.feasible(frames,collapsed,zero,RAW_CAL,NOTICE_CAL)
            exact=S.result(frames,collapsed,zero,arm)
            for k in ("recall","macro","worst","truthful","worst_raw","worst_notice"):
                assert np.isclose(exact[k],r[k]),(arm,k,exact[k],r[k])
            cuts[arm],results[arm],logs[arm]=c,r,log
            print("CAL_VARIANT",arm,r,flush=True)
            del ps,collapsed
    finally:
        J.RAW_CAL,J.NOTICE_CAL,J.MIN_CLASS=old
    chosen=max(CANDIDATES,key=lambda n:Q.quality(results[n]))
    cuts["selected"]=dict(cuts[chosen])
    cuts["prior29_fixed"]=dict(old_cuts["selected"])
    cuts["prior29_proc"]=dict(old_cuts["proc"])
    names={n:n for n in CANDIDATES}
    names.update(selected=chosen,prior29_fixed=old_selected,prior29_proc="proc")
    (out/"selection.json").write_text(json.dumps(dict(
        train=TRAIN,cal=CAL,new_cal=NEW_CAL,test=TEST,selected=chosen,
        prior_selected=old_selected,cuts=cuts,models=names,search=logs,
        raw_cal=RAW_CAL,notice_cal=NOTICE_CAL,weak_class_floor=CLASS_FLOOR,
        candidates=CANDIDATES),indent=2))
    pd.DataFrame([dict(model=n,**r) for n,r in results.items()]).to_csv(
        out/"calibration.csv",index=False)
    print("SELECTED",chosen,results[chosen],flush=True)
    return cuts,names

def evaluate(root,prior29,out):
    cuts,names=run_cal(root,prior29,out)
    rows=[];eps=[];alerts=[];trans=[]
    for seed in TEST:
        d,p=V.read(root,seed);vv=variants(p)
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        assert tr.get("processing_telemetry") is True
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for name,c in cuts.items():
            raw=vv[names[name]]
            R.exact_equivalence(d,raw,c,SPLIT)
            pp,cc=R.collapse(d,raw,c,SPLIT)
            m,e,a=T.measure(d,pp,cc,name,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a)
            print("TEST",seed,name,m["recall"],m["raw_day"],m["notice_day"],m["budget_ok"],flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps)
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
    comp=e[e.attack.eq("compromise")].groupby(["model","mode"]).detected.agg(
        ["count","sum","mean"]).reset_index()
    pairs=[H.paired(e,"selected",b) for b in ("prior29_fixed","prior29_proc","proc")]
    if names["selected"]!="ensemble":pairs.append(H.paired(e,"selected","ensemble"))
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    failures=m.loc[m.budget_ok.eq(0),["model","seed","profile","raw_day","notice_day"]]
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),
                ("compromise",comp),("alerts",pd.DataFrame(alerts)),
                ("paired",pd.DataFrame(pairs)),("transport",trans),("budget_failures",failures)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),
          "\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),
          "\nBUDGET FAILURES\n",failures.to_string(index=False),
          "\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--prior29",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    evaluate(a.root,a.prior29,a.output)

if __name__=="__main__":main()
