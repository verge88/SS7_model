"""V19: frozen integrated diagnosis under simultaneous incidents.
Independent edge evidence stays at edge granularity. No new fitting."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from . import hybrid_incidents as V8
from . import robust_incidents as V12
from . import report_consistency as V15
from . import selective_diagnosis as V17
from . import service_policy_evidence as V18
from . import link_evidence as V13
from . import degradation_evidence as V9
from . import fault_diagnosis as P
from . import incident_diagnosis as V3
from . import fault_diagnosis_health as V2
from . import unseen_report_fault as V14

TEST=tuple(range(99201,99207))
CONDITIONS=("control","combined")
META=V8.META
ARMS=("base","integrated","selective")
assert not set(TEST)&set(V12.TRAIN+V12.CAL+V12.TEST+V17.TEST+V18.TEST)
def profile(seed):return V8.PROFILES[TEST.index(seed)%3]
def lifetime(seed):return "standard" if TEST.index(seed)<3 else "long_tail"

def read(root,condition):
    ds=[];aa=[];ee=[];cols=None;source={}
    for seed in TEST:
        path=root/f"v19-{condition}-{seed}"
        d=pd.read_pickle(path/"data.pkl")
        c=json.loads((path/"columns.json").read_text())
        m=json.loads((path/"transport.json").read_text())
        a=pd.read_csv(path/"service_policy.csv");e=pd.read_csv(path/"edges.csv")
        assert len(c)==1227 and list(d.columns)==META+c
        assert d.seed.nunique()==1 and int(d.seed.iloc[0])==seed
        assert not d.duplicated(["seed","nid","t"]).any()
        assert m["seed"]==seed and m["profile"]==profile(seed)
        assert m["memory_model"]["lifetime_profile"]==lifetime(seed)
        a=d[["seed","nid","t"]].merge(a,on=["seed","nid","t"],validate="one_to_one",how="left",sort=False)
        assert a.observed.notna().all()
        V13.validate_edges(e)
        y=d.fault.eq("report_freeze");z=d.fault.eq("service_config_fault")
        mixed=y&d.attack.eq("compromise")
        if condition=="combined":
            assert d.loc[y,"fault_episode"].nunique()==12
            assert d.loc[mixed,"fault_episode"].nunique()==4 and int(mixed.sum())==48
            assert d.loc[y&~mixed,"attack"].eq("normal").all()
            assert d.loc[y&~mixed,"fault_episode"].nunique()==8
            assert d.loc[z,"fault_episode"].nunique()==8 and d.loc[z,"attack"].eq("normal").all()
            assert m["report_cache"]["frozen_snapshots"]==int(y.sum())
        else:assert not y.any() and not z.any()
        if cols is None:cols=c
        assert c==cols
        ds.append(d);aa.append(a);ee.append(e)
        source[str(seed)]=dict(background_digest=m["background_digest"],fault_episodes=m["fault_episodes"],
            policy=m["service_policy_model"],kie_wire_bytes=m["kie_wire_bytes"],probe_wire_bytes=m["probe_wire_bytes"],
            hashes={k:V9.sha(path/k) for k in ("data.pkl","columns.json","transport.json","edges.csv","service_policy.csv")})
    return pd.concat(ds,ignore_index=True),pd.concat(aa,ignore_index=True),pd.concat(ee,ignore_index=True),cols,source

def evaluate(root,condition,model,evidence_dir,calibration,out):
    d,a,e,cols,source=read(root,condition)
    cr=calibration/"calibration.json";r=json.loads(cr.read_text())
    t=time.perf_counter()
    p,state,exposure,hashes,_=V15.frozen(d,model,evidence_dir,cols)
    base_seconds=time.perf_counter()-t
    assert r["hashes"]==hashes and r["test"]==list(V17.TEST)
    assert r["chosen"]==dict(w=5,k=2,r=.1) and r["prior"]==dict(w=3,relative_change=.1)
    t=time.perf_counter()
    _,report=V17.warnings(d,r)
    policy_state=V18.policy_decision(a);policy=policy_state==2
    evidence_seconds=time.perf_counter()-t
    t=time.perf_counter();edges=V13.observe(e.assign(extra_missing=False));edge_seconds=time.perf_counter()-t
    pred=d[META].copy();pred["report_warning"]=report;pred["policy_warning"]=policy
    pred["policy_state"]=policy_state;pred["physical_degradation"]=exposure
    pred["raw_compromise"]=p["compromise"]
    res=dict(condition=condition,test=list(TEST),source=source,hashes=hashes,calibration_hash=V9.sha(cr),
        timing=dict(rows=len(d),edge_rows=len(edges),base_seconds=base_seconds,report_policy_seconds=evidence_seconds,
            edge_seconds=edge_seconds),edge=V13.edge_metrics(edges),arms={})
    scheduled,physical=V13.episodes(edges,d)
    res["edge"]["scheduled_episodes"]=dict(total=len(scheduled),detected=sum(x["confirmed_detected"] for x in scheduled))
    res["edge"]["physical_episodes"]=dict(total=len(physical),detected=sum(x["detected"] for x in physical))
    for name in ARMS:
        if name=="base":q,z,h=p,state,np.zeros(len(d),bool)
        else:
            q,z,h=V17.resolve(p,state,report,name=="selective")
            z=np.where((z==0)&policy,4,z);q={**q,"any":q["any"]|policy}
        pred[name+"_decision"]=z
        pred[name+"_attack"]=np.logical_or.reduce([q[k] for k in V3.ATTACKS])
        pred[name+"_fault"]=np.logical_or.reduce([q[k] for k in V8.CAUSES])
        pred[name+"_compromise"]=q["compromise"]
        pred[name+"_withheld"]=h
        res["arms"][name]=dict(metrics=V12.metrics(d,q,z,exposure),
            withheld_total=int(h.sum()),withheld_true_compromise=int((h&d.attack.eq("compromise").to_numpy()).sum()))
    assert np.array_equal(pred.integrated_decision.ne(0),pred.selective_decision.ne(0))
    out.mkdir(parents=True,exist_ok=True)
    pred.to_csv(out/"predictions.csv",index=False);edges.to_csv(out/"edges.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("CONDITION",condition,flush=True)

def subset(d,p,name):
    z=p.loc[d.index].copy()
    z["decision"]=z[name+"_decision"];z["attack_alarm"]=z[name+"_attack"];z["known_fault_alarm"]=z[name+"_fault"]
    ep=pd.DataFrame(V14.episode_summary(d,z))
    return dict(windows=len(z),alerts=int(z.decision.ne(0).sum()),unknown=int(z.decision.eq(4).sum()),
        attack=int(z.attack_alarm.sum()),known_fault=int(z.known_fault_alarm.sum()),
        compromise=int(z[name+"_compromise"].sum()),withheld=int(z[name+"_withheld"].sum()),
        report_warning=int(z.report_warning.sum()),policy_warning=int(z.policy_warning.sum()),
        total_episodes=len(ep),any_episodes=int(ep.any_detected.sum()),
        attack_episodes=int(ep.attack_detected.sum()),unknown_episodes=int(ep.unknown_detected.sum()))

def aggregate(root,out):
    ds=[root/f"v19-result-{c}" for c in CONDITIONS]
    rs=[json.loads((x/"summary.json").read_text()) for x in ds]
    ps=[pd.read_csv(x/"predictions.csv") for x in ds]
    for k in ("test","hashes","calibration_hash"):assert rs[0][k]==rs[1][k]
    control,combined=ps
    novel=combined.fault.isin(["report_freeze","service_config_fault"])
    common=[k for k in META if k not in ("fault","fault_episode")]
    pd.testing.assert_frame_equal(control[common],combined[common],check_exact=True)
    assert control.loc[novel,"fault"].eq("none").all()
    pd.testing.assert_frame_equal(control.loc[~novel,META],combined.loc[~novel,META],check_exact=True)
    for seed in TEST:
        a,b=[r["source"][str(seed)] for r in rs]
        assert a["background_digest"]==b["background_digest"]
        assert a["fault_episodes"]==[x for x in b["fault_episodes"] if x["kind"] not in ("report_freeze","service_config_fault")]
    masks=dict(report_only=combined.fault.eq("report_freeze")&combined.attack.eq("normal"),
        report_and_compromise=combined.fault.eq("report_freeze")&combined.attack.eq("compromise"),
        config_only=combined.fault.eq("service_config_fault"))
    out.mkdir(parents=True,exist_ok=True)
    result=dict(test=list(TEST),conditions={})
    for c,r,p in zip(CONDITIONS,rs,ps):
        groups={k:{name:subset(combined.loc[m],p,name) for name in ARMS} for k,m in masks.items()}
        result["conditions"][c]=dict(groups=groups,report=r)
        p.to_csv(out/f"{c}_predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    compact={c:dict(groups=v["groups"],edge=v["report"]["edge"],timing=v["report"]["timing"],
        arms={name:dict(any_alert=x["metrics"]["any_alert"],attack_episodes=x["metrics"]["attack_episodes"],
            compromise=x["metrics"]["heads"]["compromise"],joint=x["metrics"]["joint"],
            withheld_true_compromise=x["withheld_true_compromise"],
            violations=[k for k,y in x["metrics"]["constraints"].items() if y["false_alerts"]>y["limit"]])
            for name,x in v["report"]["arms"].items()}) for c,v in result["conditions"].items()}
    print("V19",json.dumps(compact,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","evaluate","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=CONDITIONS)
    for k in ("input","model","evidence","calibration"):p.add_argument("--"+k,type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="world":
        assert a.seed in TEST and a.condition in CONDITIONS
        mixed=a.condition=="combined"
        V8.generate(a.seed,a.out,profile(a.seed),memory_lifecycle=True,memory_lifetime_profile=lifetime(a.seed),
            save_edges=True,report_freeze=mixed,report_freeze_mode="partial" if mixed else "full",
            report_mixed=mixed,service_policy=True,service_policy_faults=mixed)
    elif a.mode=="evaluate":evaluate(a.input,a.condition,a.model,a.evidence,a.calibration,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
