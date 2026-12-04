"""V16: partial and intermittent report-cache failure, frozen cause heads.
Only already available processor-block observations are used in inference.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from . import hybrid_incidents as V8
from . import robust_incidents as V12
from . import degradation_evidence as V9
from . import report_consistency as V15
from . import unseen_report_fault as V14
from . import fault_diagnosis_health as V2
from . import incident_diagnosis as V3
from . import fault_diagnosis as P

TEST=tuple(range(96201,96207))
CONDITIONS=("control","partial","intermittent")
CAL=V12.CAL
META=V8.META
REPORT=["reported_proc_messages","reported_proc_busy_ms","reported_proc_queue_ms"]
CANDIDATES=tuple((w,k,r) for w,k in ((5,2),(5,3),(7,3),(7,4)) for r in (.10,.20,.35,.50))
assert not set(TEST)&set(V12.TRAIN+V12.CAL+V12.TEST+V14.TEST+V15.TEST)

def profile(seed):return V8.PROFILES[TEST.index(seed)%3]
def lifetime(seed):return "standard" if TEST.index(seed)<3 else "long_tail"

def evidence(d,w,k,r):
    """At least k suspicious adjacent pairs in the last w transitions.
    Current pair observed; >=k and at least ceil(w/2) valid pairs; all
    timestamps contiguous. No future, no label, no imputation of gaps.
    Warning may persist across an intervening valid updated snapshot.
    """
    assert 1<=k<=w and r>0
    q=d.sort_values(["seed","nid","t"]).reset_index(drop=True)
    order=d.reset_index(drop=True).sort_values(["seed","nid","t"]).index.to_numpy()
    assert not q.duplicated(["seed","nid","t"]).any()
    keys=[q.seed,q.nid]
    x=q[REPORT]
    ext=q.health_proc_messages
    good=q.kie_received.eq(1)&q.kie_age.eq(0)&np.isfinite(x).all(axis=1)&q.health_proc_valid.eq(1)&np.isfinite(ext)
    def shift(s):return s.groupby(keys,sort=False).shift(1)
    contiguous=q.t.sub(shift(q.t)).eq(1)
    valid=good&shift(good).fillna(False).astype(bool)&contiguous
    repeat=x.eq(x.groupby(keys,sort=False).shift(1)).all(axis=1)
    suspicious=valid&repeat&ext.ge(np.log1p(10))&shift(ext).ge(np.log1p(10))&ext.sub(shift(ext)).abs().ge(np.log1p(r))
    def total(s):return s.astype(float).groupby(keys,sort=False).transform(lambda z:z.rolling(w,min_periods=w).sum())
    av=valid&total(contiguous).eq(w)&total(valid).ge(max(k,(w+1)//2))
    hit=av&total(suspicious).ge(k)
    a=np.empty(len(q),bool);b=np.empty(len(q),bool)
    a[order]=av.to_numpy();b[order]=hit.to_numpy()
    return a,b

def calibrate(root,model,evidence_dir,previous,out):
    d,cols,source=V12.read(root,CAL)
    p,state,_,hashes,cal=V15.frozen(d,model,evidence_dir,cols)
    for s in CAL:assert source[str(s)]["hashes"]==cal["source_cal"][str(s)]["hashes"]
    assert P.confusion(V2.any_label(d),state!=0)==cal["arms"]["retrained"]["metrics"]["any_alert"]
    prior=json.loads((previous/"report_calibration.json").read_text())
    assert prior["source_hashes"]==hashes and prior["chosen"]==dict(w=3,relative_change=.1)
    assert prior["cal"]==list(CAL)
    _,old=V15.evidence(d,**prior["chosen"])
    chosen=None;tried=[]
    for w,k,r in CANDIDATES:
        av,a=evidence(d,w,k,r);checks=V15.checks(d,state,old|a)
        feasible=all(v["standalone_fp"]<=v["standalone_limit"] and v["union_fp"]<=v["union_limit"] for v in checks.values())
        q=dict(w=w,k=k,r=r)
        tried.append(dict(params=q,checks=checks,feasible=feasible,available=int(av.sum())))
        if chosen is None and feasible:chosen=q
    out.mkdir(parents=True,exist_ok=True)
    result=dict(chosen=chosen,prior=prior["chosen"],prior_hash=V9.sha(previous/"report_calibration.json"),
        hashes=hashes,cal=list(CAL),test=list(TEST),report=REPORT,tried=tried)
    (out/"calibration.json").write_text(json.dumps(result,indent=2))
    print("CALIBRATION",json.dumps(dict(chosen=chosen)),flush=True)

def read(root,condition):
    ds=[];cols=None;source={}
    for seed in TEST:
        path=root/f"v16-{condition}-{seed}"
        d=pd.read_pickle(path/"data.pkl");c=json.loads((path/"columns.json").read_text())
        m=json.loads((path/"transport.json").read_text())
        assert len(c)==1227 and list(d.columns)==META+c
        assert d.seed.nunique()==1 and int(d.seed.iloc[0])==seed
        assert not d.duplicated(["seed","nid","t"]).any()
        assert m["seed"]==seed and m["profile"]==profile(seed)
        assert m["memory_model"]["lifetime_profile"]==lifetime(seed)
        novel=d.fault.eq("report_freeze")
        active=np.zeros(len(d),bool)
        if condition=="control":assert not novel.any() and "report_cache" not in m
        else:
            eps=[x for x in m["fault_episodes"] if x["kind"]=="report_freeze"]
            assert len(eps)==8 and d.loc[novel,"attack"].eq("normal").all()
            assert d.loc[novel,"fault_episode"].nunique()==8
            for x in eps:
                assert x["mode"]==condition
                ix=d.fault_episode.eq(x["id"]).to_numpy()
                assert int(ix.sum())==x["stop"]-x["start"]
                if condition=="intermittent":ix=ix&((d.t.to_numpy()-x["start"])%2==0)
                active|=ix
            assert m["report_cache"]["frozen_snapshots"]==int(active.sum())
        if cols is None:cols=c
        assert c==cols
        d["actual_retention"]=active;ds.append(d)
        source[str(seed)]=dict(background_digest=m["background_digest"],fault_episodes=m["fault_episodes"],
            report_cache=m.get("report_cache"),hashes={k:V9.sha(path/k) for k in ("data.pkl","columns.json","transport.json")})
    return pd.concat(ds,ignore_index=True),cols,source

def evaluate(root,condition,model,evidence_dir,calibration,out):
    d,cols,source=read(root,condition)
    p,state,exposure,hashes,_=V15.frozen(d,model,evidence_dir,cols)
    cr=calibration/"calibration.json";r=json.loads(cr.read_text())
    assert r["hashes"]==hashes and r["test"]==list(TEST) and r["report"]==REPORT
    av,old=V15.evidence(d,**r["prior"])
    av2,new=evidence(d,**r["chosen"]) if r["chosen"] else (np.zeros(len(d),bool),np.zeros(len(d),bool))
    pred=d[META].copy();pred["actual_retention"]=d.actual_retention
    pred["base_decision"]=state
    pred["attack_alarm"]=np.logical_or.reduce([p[h] for h in V3.ATTACKS])
    pred["known_fault_alarm"]=np.logical_or.reduce([p[h] for h in V8.CAUSES])
    pred["fresh_kie"]=(d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy()
    pred["v15_available"]=av;pred["v16_available"]=av2
    res=dict(condition=condition,test=list(TEST),source=source,hashes=hashes,
        calibration_hash=V9.sha(cr),chosen=r["chosen"],arms={})
    for name,warn in (("base",np.zeros(len(d),bool)),("v15",old),("v16",old|new)):
        decision=np.where((state==0)&warn,4,state)
        assert np.array_equal(decision[state!=0],state[state!=0])
        pred[name+"_decision"]=decision;pred[name+"_warning"]=warn
        res["arms"][name]=dict(any_alert=P.confusion(V2.any_label(d),decision!=0),
            normal_checks=V15.checks(d,state,warn))
    out.mkdir(parents=True,exist_ok=True)
    pred.to_csv(out/"predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("CONDITION",condition,flush=True)

def matched(d,p,name):
    # Three consecutive alert windows, same criterion as V14/V15.
    z=p.loc[d.index].copy();z["decision"]=z[name+"_decision"]
    ep=pd.DataFrame(V14.episode_summary(d,z))
    hit=z.decision.ne(0);w=z[name+"_warning"]
    return dict(windows=len(z),alerts=int(hit.sum()),unknown=int(z.decision.eq(4).sum()),
        warnings=int(w.sum()),attack=int(z.attack_alarm.sum()),known_fault=int(z.known_fault_alarm.sum()),
        episodes=int(ep.any_detected.sum()),unknown_episodes=int(ep.unknown_detected.sum()),
        total_episodes=len(ep),active_windows=int(z.actual_retention.sum()),
        active_alerts=int((hit&z.actual_retention).sum()),
        inactive_alerts=int((hit&~z.actual_retention).sum()),
        median_delay=float(ep.loc[ep.any_detected,"any_delay_windows"].median()) if ep.any_detected.any() else None)

def aggregate(root,out):
    ds=[root/f"v16-result-{c}" for c in CONDITIONS]
    rs=[json.loads((x/"summary.json").read_text()) for x in ds]
    ps=[pd.read_csv(x/"predictions.csv") for x in ds]
    for r in rs[1:]:
        for k in ("test","hashes","calibration_hash","chosen"):assert r[k]==rs[0][k]
    control=ps[0];partial=ps[1];intermittent=ps[2]
    pd.testing.assert_frame_equal(partial[META],intermittent[META],check_exact=True)
    novel=partial.fault.eq("report_freeze")
    assert control.loc[novel,"fault"].eq("none").all()
    for q,r in zip(ps[1:],rs[1:]):
        common=[k for k in META if k not in ("fault","fault_episode")]
        pd.testing.assert_frame_equal(control[common],q[common],check_exact=True)
        pd.testing.assert_frame_equal(control.loc[~novel,META],q.loc[~novel,META],check_exact=True)
        for seed in TEST:
            a,b=rs[0]["source"][str(seed)],r["source"][str(seed)]
            assert a["background_digest"]==b["background_digest"]
            assert a["fault_episodes"]==[x for x in b["fault_episodes"] if x["kind"]!="report_freeze"]
    for seed in TEST:
        a,b=[r["source"][str(seed)]["fault_episodes"] for r in rs[1:]]
        assert [{k:v for k,v in x.items() if k!="mode"} for x in a]==[{k:v for k,v in x.items() if k!="mode"} for x in b]
    out.mkdir(parents=True,exist_ok=True)
    summary=dict(chosen=rs[0]["chosen"],test=list(TEST),conditions={})
    for c,r,q in zip(CONDITIONS,rs,ps):
        z={name:matched(partial.loc[novel],q,name) for name in ("base","v15","v16")}
        summary["conditions"][c]=dict(matched=z,arms=r["arms"],
            coverage=dict(v15=int(q.loc[novel,"v15_available"].sum()),v16=int(q.loc[novel,"v16_available"].sum())))
        q.to_csv(out/f"{c}_predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print("V16",json.dumps(summary,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","calibrate","evaluate","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=CONDITIONS)
    for k in ("input","model","evidence","calibration","previous"):p.add_argument("--"+k,type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="world":
        assert a.seed in TEST and a.condition in CONDITIONS
        V8.generate(a.seed,a.out,profile(a.seed),memory_lifecycle=True,memory_lifetime_profile=lifetime(a.seed),
            report_freeze=a.condition!="control",report_freeze_mode="full" if a.condition=="control" else a.condition)
    elif a.mode=="calibrate":calibrate(a.input,a.model,a.evidence,a.previous,a.out)
    elif a.mode=="evaluate":evaluate(a.input,a.condition,a.model,a.evidence,a.calibration,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
