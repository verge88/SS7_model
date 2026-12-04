"""V15: independent report-content consistency evidence.

Causal repeated-content test on already observed, fresh KIE fields and
independent processor measurements. No novel-fault samples in calibration.
Frozen V12-B and V9 models; no new cause diagnosis.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import hybrid_incidents as V8
from . import robust_incidents as V12
from . import degradation_evidence as V9
from . import incident_diagnosis as V3
from . import fault_diagnosis_health as V2
from . import fault_diagnosis as P
from . import unseen_report_fault as V14
from . import link_evidence as V13
from .network import OPS

TEST=tuple(range(95201,95207))
CONDITIONS=V14.CONDITIONS
SOURCE=V13.SOURCE
META=V8.META
CAL=V12.CAL
# Fixed search order; choose first feasible from negative calibration only.
CANDIDATES=tuple((w,r) for w in (3,4,5,6) for r in (.10,.20,.35,.50))
BUDGET=.001
REPORT=["reported_"+d+"_"+op for d in ("in","out") for op in OPS]+[
    "reported_drop","reported_proc_messages","reported_proc_busy_ms","reported_proc_queue_ms"]
assert not set(TEST)&set(V12.TRAIN+V12.CAL+V12.TEST+V13.TEST+V14.TEST)

def profile(seed):return V8.PROFILES[TEST.index(seed)%3]
def lifetime(seed):return "standard" if TEST.index(seed)<3 else "long_tail"

def evidence(d,w,relative_change):
    """Return observation adequacy and alarm, aligned to input rows.
    Require all w consecutive fresh snapshots, exact equality of the
    selected aggregate report fields, and independent count variation
    across the same w observed intervals. No future or truth columns.
    A positive is a content-consistency warning, not proof of stale data.
    """
    assert w>=2 and relative_change>0
    q=d.sort_values(["seed","nid","t"]).reset_index(drop=True)
    order=d.reset_index(drop=True).sort_values(["seed","nid","t"]).index.to_numpy()
    assert not q.duplicated(["seed","nid","t"]).any()
    keys=[q.seed,q.nid]
    x=q[REPORT]
    prev=x.groupby(keys,sort=False).shift(1)
    current=q.kie_received.eq(1)&q.kie_age.eq(0)&np.isfinite(x).all(axis=1)
    continuous=q.t.sub(q.t.groupby(keys,sort=False).shift(1)).eq(1)
    fresh_pair=current&current.groupby(keys,sort=False).shift(1).fillna(False).astype(bool)&continuous
    same=fresh_pair&x.eq(prev).all(axis=1)
    def roll(s,n,op):
        return s.groupby(keys,sort=False).transform(lambda z:getattr(z.rolling(n,min_periods=n),op)())
    run=roll(same.astype(float),w-1,"sum").eq(w-1)
    covered=roll(fresh_pair.astype(float),w-1,"sum").eq(w-1)
    ext=q.health_proc_messages.where(q.health_proc_valid.eq(1)&np.isfinite(q.health_proc_messages))
    low=roll(ext,w,"min");high=roll(ext,w,"max")
    valid=covered&low.notna()&high.notna()
    # health_proc_messages is log(1+count). Require at least 10
    # independently observed messages per interval, so idle equality is
    # not a warning. A ratio in 1+count avoids overflow.
    alarm=valid&run&low.ge(np.log1p(10))&(high-low).ge(np.log1p(relative_change))
    av=np.empty(len(q),bool);p=np.empty(len(q),bool)
    av[order]=valid.to_numpy();p[order]=alarm.to_numpy()
    assert not (p&~av).any()
    return av,p

def frozen(d,model_dir,evidence_dir,cols):
    mpath=model_dir/"robust.joblib";epath=evidence_dir/"evidence.joblib"
    cal=json.loads((model_dir/"calibration.json").read_text())
    ecal=json.loads((evidence_dir/"calibration.json").read_text())
    assert cal["train"]==list(V12.TRAIN) and cal["cal"]==list(CAL)
    assert V9.sha(mpath)==cal["model_sha256"]
    assert V9.sha(epath)==ecal["evidence_sha256"]==cal["source_hashes"]["v9"]
    b=joblib.load(mpath);ev=joblib.load(epath)
    assert b["features"]==cols==cal["features"] and set(REPORT)<=set(cols)
    cuts=cal["arms"]["retrained"]
    scores=V12.scores(d,b)
    p,state,alarm=V12.decisions(scores,cuts["cuts"],V9.score(d,ev,"pooled"),cuts["evidence_cut"])
    hashes=dict(model=V9.sha(mpath),calibration=V9.sha(model_dir/"calibration.json"),evidence=V9.sha(epath))
    return p,state,alarm,hashes,cal

def checks(d,state,alarm):
    res={}
    normal=~V2.any_label(d);already=state!=0
    for seed in sorted(d.seed.unique()):
        n=d.seed.eq(seed).to_numpy()&normal
        res[str(seed)]=dict(normal=int(n.sum()),standalone_fp=int((n&alarm).sum()),
            extra_fp=int((n&alarm&~already).sum()),union_fp=int((n&(alarm|already)).sum()),
            base_fp=int((n&already).sum()),standalone_limit=int(np.floor(BUDGET*n.sum())),
            union_limit=int(np.floor(.009*n.sum())))
    return res

def calibrate(root,model_dir,evidence_dir,out):
    d,cols,source=V12.read(root,CAL)
    p,state,alarm,hashes,cal=frozen(d,model_dir,evidence_dir,cols)
    for seed in CAL:
        assert source[str(seed)]["hashes"]==cal["source_cal"][str(seed)]["hashes"]
    assert not d.fault.eq("report_freeze").any()
    assert P.confusion(V2.any_label(d),state!=0)==cal["arms"]["retrained"]["metrics"]["any_alert"]
    tried=[];chosen=None
    for w,r in CANDIDATES:
        av,a=evidence(d,w,r);c=checks(d,state,a)
        feasible=all(v["standalone_fp"]<=v["standalone_limit"] and v["union_fp"]<=v["union_limit"] for v in c.values())
        tried.append(dict(w=w,relative_change=r,checks=c,feasible=feasible,
            available=int(av.sum()),other_incident_warnings=int((a&V2.any_label(d)).sum())))
        if chosen is None and feasible:chosen=dict(w=w,relative_change=r)
    # Explicitly disable the channel if no candidate meets the budgets.
    result=dict(source=SOURCE,source_hashes=hashes,source_cal=source,cal=list(CAL),
        test=list(TEST),report_fields=REPORT,candidates=tried,chosen=chosen)
    out.mkdir(parents=True,exist_ok=True)
    (out/"report_calibration.json").write_text(json.dumps(result,indent=2))
    print("REPORT_CALIBRATION",json.dumps(dict(chosen=chosen,candidates=tried),indent=2),flush=True)

def read(root,condition):
    ds=[];cols=None;source={}
    for seed in TEST:
        p=root/f"v15-{condition}-{seed}"
        d=pd.read_pickle(p/"data.pkl")
        c=json.loads((p/"columns.json").read_text())
        m=json.loads((p/"transport.json").read_text())
        assert len(c)==1227 and list(d.columns)==META+c
        assert d.seed.nunique()==1 and int(d.seed.iloc[0])==seed
        assert not d.duplicated(["seed","nid","t"]).any()
        assert m["seed"]==seed and m["profile"]==profile(seed)
        assert m["memory_model"]["lifetime_profile"]==lifetime(seed)
        novel=d.fault.eq("report_freeze")
        if condition=="report_freeze":
            assert novel.any() and d.loc[novel,"attack"].eq("normal").all()
            assert d.loc[novel,"fault_episode"].nunique()==8
            assert m["report_cache"]["frozen_snapshots"]==int(novel.sum())
        else:assert not novel.any() and "report_cache" not in m
        if cols is None:cols=c
        assert c==cols
        ds.append(d)
        source[str(seed)]=dict(profile=profile(seed),lifetime=lifetime(seed),
            background_digest=m["background_digest"],fault_episodes=m["fault_episodes"],
            report_cache=m.get("report_cache"),
            kie_wire_bytes=m["kie_wire_bytes"],probe_wire_bytes=m["probe_wire_bytes"],
            hashes={k:V9.sha(p/k) for k in ("data.pkl","columns.json","transport.json")})
    return pd.concat(ds,ignore_index=True),cols,source


def evaluate(root,condition,model_dir,evidence_dir,calibration,out):
    d,cols,source=read(root,condition)
    p,state,alarm,hashes,cal=frozen(d,model_dir,evidence_dir,cols)
    cr=calibration/"report_calibration.json"
    r=json.loads(cr.read_text())
    assert r["source_hashes"]==hashes and r["test"]==list(TEST)
    assert r["cal"]==list(CAL) and r["report_fields"]==REPORT
    av,warning=(evidence(d,**r["chosen"]) if r["chosen"] is not None
        else (np.zeros(len(d),bool),np.zeros(len(d),bool)))
    new=np.where((state==0)&warning,4,state)
    assert np.array_equal(new[state!=0],state[state!=0])
    a=np.logical_or.reduce([p[h] for h in V3.ATTACKS])
    f=np.logical_or.reduce([p[h] for h in V8.CAUSES])
    pred=d[META].copy();pred["base_decision"]=state;pred["decision"]=new
    pred["attack_alarm"]=a;pred["known_fault_alarm"]=f
    pred["base_generic_alarm"]=p["any"];pred["generic_alarm"]=p["any"]|warning;pred["degradation_alarm"]=alarm
    pred["fresh_kie"]=(d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy()
    pred["report_observation_available"]=av;pred["report_warning"]=warning
    for h in V8.HEADS:pred[h+"_alarm"]=p[h] if h!="any" else p[h]|warning
    p2={**p,"any":p["any"]|warning}
    out.mkdir(parents=True,exist_ok=True)
    res=dict(source=SOURCE,source_worlds=source,condition=condition,test=list(TEST),
        hashes=hashes,report_calibration_hash=V9.sha(cr),chosen=r["chosen"],
        base_metrics=V12.metrics(d,p,state,alarm),augmented_metrics=V12.metrics(d,p2,new,alarm),
        report_normal_checks=checks(d,state,warning),
        report_available=int(av.sum()),report_warnings=int(warning.sum()))
    pred.to_csv(out/"predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("CONDITION",condition,json.dumps(res["augmented_metrics"]["any_alert"]),flush=True)

def aggregate(root,out):
    ds=[root/f"v15-result-{c}" for c in CONDITIONS]
    rs=[json.loads((d/"summary.json").read_text()) for d in ds]
    for k in ("source","test","hashes","report_calibration_hash","chosen"):assert rs[0][k]==rs[1][k],k
    ps=[pd.read_csv(d/"predictions.csv") for d in ds]
    common=[k for k in META if k not in ("fault","fault_episode")]
    pd.testing.assert_frame_equal(ps[0][common],ps[1][common],check_exact=True)
    novel=ps[1].fault.eq("report_freeze")
    assert ps[0].loc[novel,"fault"].eq("none").all()
    pd.testing.assert_frame_equal(ps[0].loc[~novel,META],ps[1].loc[~novel,META],check_exact=True)
    for seed in TEST:
        a,b=[r["source_worlds"][str(seed)] for r in rs]
        assert a["background_digest"]==b["background_digest"]
        assert a["fault_episodes"]==[x for x in b["fault_episodes"] if x["kind"]!="report_freeze"]
        assert sum(x["kind"]=="report_freeze" for x in b["fault_episodes"])==8
    out.mkdir(parents=True,exist_ok=True)
    result=dict(test=list(TEST),source=SOURCE,chosen=rs[0]["chosen"],conditions={})
    for condition,r,p in zip(CONDITIONS,rs,ps):
        d=ps[1].loc[novel]
        base=p.copy();base["decision"]=base.base_decision
        base["generic_alarm"]=base["any_alarm"]=base.base_generic_alarm
        # The evidence episode metric uses the same three consecutive
        # warnings as any-alert metrics, not just one warning per episode.
        ev=p.copy();ev["decision"]=np.where(p.report_warning,4,0)
        z={}
        for name,frame in (("base",base),("augmented",p),("report_evidence",ev)):
            ep=pd.DataFrame(V14.episode_summary(d,frame))
            q=V14.window_summary(frame.loc[novel])
            q["episodes"]={k:int(ep[k+"_detected"].sum()) for k in ("any","unknown","attack","known_fault")}
            q["total_episodes"]=len(ep)
            delay=ep.loc[ep.any_detected,"any_delay_windows"]
            q["median_delay_windows"]=float(delay.median()) if len(delay) else None
            if name=="report_evidence":
                # V14's other inherited alarms are not evidence-channel outputs.
                q={k:q[k] for k in ("windows","any_alert","no_alert","total_episodes","median_delay_windows")}
                q["episodes"]=int(ep.any_detected.sum())
                q["available"]=int(p.loc[novel,"report_observation_available"].sum())
            z[name]=q
            ep.to_csv(out/f"{condition}_{name}_episodes.csv",index=False)
        z["warning_with_existing_attack"]=int((novel&p.report_warning&p.attack_alarm).sum())
        z["warning_with_existing_fault"]=int((novel&p.report_warning&p.known_fault_alarm).sum())
        result["conditions"][condition]=dict(matched=z,base_metrics=r["base_metrics"],
            augmented_metrics=r["augmented_metrics"],report_normal_checks=r["report_normal_checks"],
            report_available=r["report_available"],report_warnings=r["report_warnings"])
        p.to_csv(out/f"{condition}_predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    compact=dict(chosen=result["chosen"],conditions={k:dict(matched=v["matched"],
        base_any=v["base_metrics"]["any_alert"],augmented_any=v["augmented_metrics"]["any_alert"],
        normal_checks=v["report_normal_checks"],report_available=v["report_available"],
        report_warnings=v["report_warnings"]) for k,v in result["conditions"].items()})
    print("V15",json.dumps(compact,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","calibrate","evaluate","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=CONDITIONS)
    for k in ("input","model","evidence","calibration"):p.add_argument("--"+k,type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="world":
        assert a.seed in TEST and a.condition in CONDITIONS
        V8.generate(a.seed,a.out,profile(a.seed),memory_lifecycle=True,
                    memory_lifetime_profile=lifetime(a.seed),report_freeze=a.condition=="report_freeze")
    elif a.mode=="calibrate":calibrate(a.input,a.model,a.evidence,a.out)
    elif a.mode=="evaluate":evaluate(a.input,a.condition,a.model,a.evidence,a.calibration,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
