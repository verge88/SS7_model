"""V14: paired novel report-cache fault evaluation, no model fitting.

Both conditions use the unchanged V12-B models and V9 physical evidence.
The unseen fault is not an output class. Report true incident detection,
unsupported known-class attribution, and unspecified-cause decisions
separately. Counterfactual control has the same offered traffic and
scheduled old incidents, not necessarily identical realized transport.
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
from . import fault_diagnosis as P
from . import link_evidence as V13
from . import fault_diagnosis_health as V2

TEST=tuple(range(94201,94207))
CONDITIONS=("control","report_freeze")
SOURCE=V13.SOURCE
META=V8.META
assert not set(TEST)&set(V12.TRAIN+V12.CAL+V12.TEST+V13.TEST)

def profile(seed):return V8.PROFILES[TEST.index(seed)%3]
def lifetime(seed):return "standard" if TEST.index(seed)<3 else "long_tail"

def read(root,condition):
    ds=[];cols=None;source={}
    for seed in TEST:
        p=root/f"v14-{condition}-{seed}"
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

def evaluate(root,condition,model_dir,evidence_dir,out):
    d,cols,source=read(root,condition)
    mpath=model_dir/"robust.joblib";epath=evidence_dir/"evidence.joblib"
    cal=json.loads((model_dir/"calibration.json").read_text())
    ecal=json.loads((evidence_dir/"calibration.json").read_text())
    assert cal["train"]==list(V12.TRAIN) and cal["cal"]==list(V12.CAL)
    assert V9.sha(mpath)==cal["model_sha256"]
    assert V9.sha(epath)==ecal["evidence_sha256"]==cal["source_hashes"]["v9"]
    b=joblib.load(mpath);ev=joblib.load(epath)
    assert b["features"]==cols==cal["features"]
    cuts=cal["arms"]["retrained"]
    scores=V12.scores(d,b)
    p,state,alarm=V12.decisions(scores,cuts["cuts"],V9.score(d,ev,"pooled"),cuts["evidence_cut"])
    a=np.logical_or.reduce([p[h] for h in V3.ATTACKS])
    f=np.logical_or.reduce([p[h] for h in V8.CAUSES])
    pred=d[META].copy()
    pred["decision"]=state;pred["attack_alarm"]=a;pred["known_fault_alarm"]=f
    pred["generic_alarm"]=p["any"];pred["degradation_alarm"]=alarm
    pred["fresh_kie"]=(d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy()
    for h in V8.HEADS:pred[h+"_alarm"]=p[h]
    out.mkdir(parents=True,exist_ok=True)
    res=dict(source=SOURCE,source_worlds=source,condition=condition,test=list(TEST),
        model_hash=V9.sha(mpath),calibration_hash=V9.sha(model_dir/"calibration.json"),
        evidence_hash=V9.sha(epath),metrics=V12.metrics(d,p,state,alarm))
    pred.to_csv(out/"predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("CONDITION",condition,json.dumps(res["metrics"]["any_alert"]),flush=True)

def window_summary(p):
    state=p.decision.to_numpy()
    return dict(windows=len(p),any_alert=int((state!=0).sum()),
        unknown=int((state==4).sum()),attack_alarm=int(p.attack_alarm.sum()),
        known_fault_alarm=int(p.known_fault_alarm.sum()),fresh_kie=int(p.fresh_kie.sum()),
        no_alert=int((state==0).sum()),decision_counts=[int((state==i).sum()) for i in range(5)],
        by_head={h:int(p[h+"_alarm"].sum()) for h in V8.HEADS})

def episode_summary(d,p):
    # d contains positive novel episode labels. All control predictions are
    # evaluated over those same matched node-time intervals.
    rows=[]
    for (s,n,ep),q in d.groupby(["seed","nid","fault_episode"]):
        q=q.sort_values("t")
        row=dict(seed=int(s),node=int(n),episode=int(ep),role=q.role.iloc[0],windows=len(q))
        z=p.loc[q.index];t=z.t.to_numpy()
        for name,alarm in (("any",z.decision.ne(0)),("unknown",z.decision.eq(4)),
                           ("attack",z.attack_alarm),("known_fault",z.known_fault_alarm)):
            a=alarm.to_numpy(bool)
            hit=np.flatnonzero(a[2:]&a[1:-1]&a[:-2]&(t[2:]-t[1:-1]==1)&(t[1:-1]-t[:-2]==1))+2
            row[name+"_detected"]=bool(len(hit))
            row[name+"_delay_windows"]=int(t[hit[0]]-t[0]) if len(hit) else None
        rows.append(row)
    return rows

def aggregate(root,out):
    ds=[root/f"v14-result-{c}" for c in CONDITIONS]
    rs=[json.loads((d/"summary.json").read_text()) for d in ds]
    for k in ("source","test","model_hash","calibration_hash","evidence_hash"):assert rs[0][k]==rs[1][k],k
    ps=[pd.read_csv(d/"predictions.csv") for d in ds]
    common=[k for k in META if k not in ("fault","fault_episode")]
    pd.testing.assert_frame_equal(ps[0][common],ps[1][common],check_exact=True)
    novel=ps[1].fault.eq("report_freeze")
    assert novel.sum()>0
    assert ps[0].loc[novel,"fault"].eq("none").all()
    pd.testing.assert_frame_equal(ps[0].loc[~novel,META],ps[1].loc[~novel,META],check_exact=True)
    for seed in TEST:
        a,b=[r["source_worlds"][str(seed)] for r in rs]
        assert a["background_digest"]==b["background_digest"]
        assert a["fault_episodes"]==[x for x in b["fault_episodes"] if x["kind"]!="report_freeze"]
        assert sum(x["kind"]=="report_freeze" for x in b["fault_episodes"])==8
    summary=dict(test=list(TEST),source=SOURCE,conditions={},matched_episode_transitions={})
    out.mkdir(parents=True,exist_ok=True)
    episodes=[]
    for condition,r,p in zip(CONDITIONS,rs,ps):
        ep=pd.DataFrame(episode_summary(ps[1].loc[novel],p))
        episodes.append(ep)
        z=window_summary(p.loc[novel])
        z["episodes"]={name:int(ep[name+"_detected"].sum()) for name in ("any","unknown","attack","known_fault")}
        z["total_episodes"]=len(ep)
        z["by_role"]={}
        for role in V8.ROLES:
            e=ep[ep.role.eq(role)]
            z["by_role"][role]=dict(total=len(e),**{name:int(e[name+"_detected"].sum()) for name in ("any","unknown","attack","known_fault")})
        delays=ep.loc[ep.any_detected,"any_delay_windows"]
        z["median_any_delay_windows"]=float(delays.median()) if len(delays) else None
        summary["conditions"][condition]=dict(matched_windows=z,full_metrics=r["metrics"],source_worlds=r["source_worlds"])
        p.to_csv(out/f"{condition}_predictions.csv",index=False)
        ep.to_csv(out/f"{condition}_matched_episodes.csv",index=False)
    e0,e1=episodes
    pd.testing.assert_frame_equal(e0[["seed","node","episode"]],e1[["seed","node","episode"]],check_exact=True)
    for name in ("any","unknown","attack","known_fault"):
        a=e0[name+"_detected"];b=e1[name+"_detected"]
        summary["matched_episode_transitions"][name]=dict(neither=int((~a&~b).sum()),
            control_only=int((a&~b).sum()),fault_only=int((~a&b).sum()),both=int((a&b).sum()))
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    compact=dict(matched_episode_transitions=summary["matched_episode_transitions"],
        conditions={k:dict(matched_windows=v["matched_windows"],any_alert=v["full_metrics"]["any_alert"],
            attack_episodes=v["full_metrics"]["attack_episodes"],joint=v["full_metrics"]["joint"],
            violations=[a for a,b in v["full_metrics"]["constraints"].items() if b["false_alerts"]>b["limit"]])
            for k,v in summary["conditions"].items()})
    print("V14",json.dumps(compact,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","evaluate","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=CONDITIONS)
    for k in ("input","model","evidence"):p.add_argument("--"+k,type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="world":
        assert a.seed in TEST and a.condition in CONDITIONS
        V8.generate(a.seed,a.out,profile(a.seed),memory_lifecycle=True,
                    memory_lifetime_profile=lifetime(a.seed),report_freeze=a.condition=="report_freeze")
    elif a.mode=="evaluate":evaluate(a.input,a.condition,a.model,a.evidence,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
