"""V20: frozen integrated architecture, joint calibration and independent validation.
No change to the simulator, features, classifier weights or physical rules.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import hybrid_incidents as V8
from . import robust_incidents as V12
from . import selective_diagnosis as V17
from . import service_policy_evidence as V18
from . import integrated_diagnosis as V19
from . import link_evidence as V13
from . import degradation_evidence as V9
from . import fault_diagnosis as P
from . import incident_diagnosis as V3
from . import incident_allocation as A
from . import fault_diagnosis_health as V2
from . import route_diagnosis as V7

CAL=tuple(range(100101,100113))
TEST=tuple(range(100201,100213))
CONDITIONS=V19.CONDITIONS
META=V8.META
ARMS=("original","joint")
PRIMARY=.007
TOTAL=.008
assert not set(CAL)&set(TEST)
assert not set(CAL+TEST)&set(V12.TRAIN+V12.CAL+V12.TEST+V17.TEST+V18.TEST+V19.TEST)

def split(seed):
    if seed in CAL:return "cal"
    if seed in TEST:return "test"
    raise ValueError(seed)
def index(seed):return (CAL if seed in CAL else TEST).index(seed)
def profile(seed):return V8.PROFILES[index(seed)%3]
def lifetime(seed):return "standard" if index(seed)%6<3 else "long_tail"
def cal_condition(seed):return CONDITIONS[index(seed)//6]
def cal_specs():return [(s,cal_condition(s)) for s in CAL]

def read(root,specs):
    ds=[];aa=[];ee=[];cols=None;source={}
    for seed,condition in specs:
        path=root/f"v20-{split(seed)}-{condition}-{seed}"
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
        source[str(seed)]=dict(condition=condition,profile=profile(seed),lifetime=lifetime(seed),background_digest=m["background_digest"],fault_episodes=m["fault_episodes"],
            policy=m["service_policy_model"],kie_wire_bytes=m["kie_wire_bytes"],probe_wire_bytes=m["probe_wire_bytes"],
            hashes={k:V9.sha(path/k) for k in ("data.pkl","columns.json","transport.json","edges.csv","service_policy.csv")})
    return pd.concat(ds,ignore_index=True),pd.concat(aa,ignore_index=True),pd.concat(ee,ignore_index=True),cols,source


def load_frozen(model,evidence_dir,previous):
    mp=model/"robust.joblib";ep=evidence_dir/"evidence.joblib"
    cal=json.loads((model/"calibration.json").read_text())
    ecal=json.loads((evidence_dir/"calibration.json").read_text())
    rp=previous/"calibration.json";r=json.loads(rp.read_text())
    assert cal["train"]==list(V12.TRAIN) and cal["cal"]==list(V12.CAL)
    assert V9.sha(mp)==cal["model_sha256"]
    assert V9.sha(ep)==ecal["evidence_sha256"]==cal["source_hashes"]["v9"]
    hashes=dict(model=V9.sha(mp),calibration=V9.sha(model/"calibration.json"),evidence=V9.sha(ep))
    assert r["hashes"]==hashes and r["test"]==list(V17.TEST)
    assert r["prior"]==dict(w=3,relative_change=.1) and r["chosen"]==dict(w=5,k=2,r=.1)
    hashes["report_calibration"]=V9.sha(rp)
    b=joblib.load(mp);ev=joblib.load(ep)
    assert b["features"]==cal["features"]
    original=cal["arms"]["retrained"]
    return b,ev,r,hashes,dict(cuts=original["cuts"],evidence_cut=original["evidence_cut"])

def evidence(d,a,r):
    _,report=V17.warnings(d,r)
    policy_state=V18.policy_decision(a)
    return report,policy_state

def decide(s,cuts,exposure_score,exposure_cut,fixed):
    p,z,_=V7.decide(s,cuts)
    ex=exposure_score>exposure_cut
    extra=ex|fixed
    q={**p,"any":p["any"]|extra}
    state=np.where((z==0)&extra,4,z)
    assert np.array_equal(state!=0,(z!=0)|extra)
    assert np.array_equal(state[z!=0],z[z!=0])
    return q,state,ex

def metrics(d,q,z,ex):
    m=V12.metrics(d,q,z,ex)
    m["by_seed_attack_episodes"]={}
    attack=np.logical_or.reduce([q[k] for k in V3.ATTACKS])
    ep=pd.DataFrame(P.episode_detection(d,attack,"attack"))
    for s,g in ep.groupby("seed"):
        m["by_seed_attack_episodes"][str(int(s))]=dict(total=len(g),detected=int(g.detected.sum()))
    return m

def calibrate(root,model,evidence_dir,previous,out):
    d,a,e,cols,source=read(root,cal_specs());del e
    b,ev,r,hashes,original=load_frozen(model,evidence_dir,previous)
    assert cols==b["features"]
    scores=V12.scores(d,b);es=V9.score(d,ev,"pooled")
    report,policy=evidence(d,a,r);fixed=report|(policy==2)
    # Fixed independent evidence participates in the exact normal-union
    # constraint of the primary threshold search (not the class constraints).
    cuts,search=A.choose(d,scores,original["cuts"],V8.CAUSES,budget=PRIMARY,fixed=fixed)
    p,z,_=V7.decide(scores,cuts);z=np.where((z==0)&fixed,4,z)
    ec=V9.calibrate(d,es,z,budget=TOTAL)
    joint=dict(cuts=cuts,evidence_cut=ec)
    res=dict(cal=list(CAL),test=list(TEST),hashes=hashes,source_cal=source,
        primary=PRIMARY,total=TOTAL,search=search,arms={},parameters=dict(original=original,joint=joint))
    for name,params in res["parameters"].items():
        q,z,ex=decide(scores,params["cuts"],es,params["evidence_cut"],fixed)
        m=metrics(d,q,z,ex)
        res["arms"][name]=m
        if name=="joint":
            checks=A.report_constraints(d,q,V8.CAUSES,budget=TOTAL)
            assert all(x["false_alerts"]<=x["limit"] for x in checks.values())
            res["joint_cal_checks"]=checks
    out.mkdir(parents=True,exist_ok=True)
    (out/"calibration.json").write_text(json.dumps(res,indent=2))
    print("CALIBRATION",json.dumps({a:m["any_alert"] for a,m in res["arms"].items()}),flush=True)

def evaluate(root,condition,model,evidence_dir,previous,calibration,out):
    d,a,e,cols,source=read(root,[(s,condition) for s in TEST])
    t=time.perf_counter()
    b,ev,r,hashes,original=load_frozen(model,evidence_dir,previous)
    scores=V12.scores(d,b);es=V9.score(d,ev,"pooled")
    infer=time.perf_counter()-t
    assert b["features"]==cols
    cr=calibration/"calibration.json";c=json.loads(cr.read_text())
    assert c["hashes"]==hashes and c["test"]==list(TEST) and c["cal"]==list(CAL)
    assert c["parameters"]["original"]==original and c["primary"]==PRIMARY and c["total"]==TOTAL
    report,policy=evidence(d,a,r);fixed=report|(policy==2)
    edges=V13.observe(e.assign(extra_missing=False))
    scheduled,physical=V13.episodes(edges,d)
    edge=V13.edge_metrics(edges)
    edge["scheduled_episodes"]=dict(total=len(scheduled),detected=sum(x["confirmed_detected"] for x in scheduled))
    edge["physical_episodes"]=dict(total=len(physical),detected=sum(x["detected"] for x in physical))
    pred=d[META].copy();pred["report_warning"]=report;pred["policy_warning"]=policy==2;pred["policy_state"]=policy
    pred["physical_score"]=es
    res=dict(condition=condition,test=list(TEST),source=source,hashes=hashes,calibration_hash=V9.sha(cr),
        inference_seconds=infer,rows=len(d),edge=edge,arms={})
    for name in ARMS:
        par=c["parameters"][name]
        q,z,ex=decide(scores,par["cuts"],es,par["evidence_cut"],fixed)
        pred[name+"_decision"]=z
        pred[name+"_attack"]=np.logical_or.reduce([q[k] for k in V3.ATTACKS])
        pred[name+"_fault"]=np.logical_or.reduce([q[k] for k in V8.CAUSES])
        pred[name+"_compromise"]=q["compromise"];pred[name+"_withheld"]=False
        pred[name+"_physical"]=ex
        for h in V8.HEADS:pred[name+"_"+h]=q[h]
        res["arms"][name]=metrics(d,q,z,ex)
    out.mkdir(parents=True,exist_ok=True)
    pred.to_csv(out/"predictions.csv",index=False);edges.to_csv(out/"edges.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("CONDITION",condition,json.dumps({a:m["any_alert"] for a,m in res["arms"].items()}),flush=True)

def paired_stats(arms):
    """Resample matched seed pairs within the six design strata.
    Two seeds/stratum: descriptive conditional uncertainty only."""
    s=list(TEST);rng=np.random.default_rng(100300)
    # Each column of ix indexes a world in the exact same stratum.
    ix=np.concatenate([rng.choice([i,i+6],size=(10000,2),replace=True) for i in range(6)],axis=1)
    res={}
    for metric in ("recall","fpr","attack_episode_recall"):
        vals=[]
        for name in ARMS:
            m=arms[name]
            if metric=="attack_episode_recall":
                a=np.array([[m["by_seed_attack_episodes"][str(k)]["detected"],m["by_seed_attack_episodes"][str(k)]["total"]] for k in s])
            else:
                q=[m["by_seed"][str(k)]["any_alert"] for k in s]
                a=np.array([[z["tp"],z["tp"]+z["fn"]] if metric=="recall" else [z["fp"],z["fp"]+z["tn"]] for z in q])
            assert (a[:,1]>0).all()
            totals=a[ix].sum(axis=1)
            vals.append((float(a[:,0].sum()/a[:,1].sum()),totals[:,0]/totals[:,1]))
        delta=vals[1][1]-vals[0][1]
        res[metric]=dict(original=vals[0][0],joint=vals[1][0],delta=vals[1][0]-vals[0][0],
            paired_ci95=np.quantile(delta,[.025,.975]).tolist())
    return res

def aggregate(root,out):
    ds=[root/f"v20-result-{c}" for c in CONDITIONS]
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
    res=dict(cal=list(CAL),test=list(TEST),conditions={})
    for c,r,p in zip(CONDITIONS,rs,ps):
        groups={k:{name:V19.subset(combined.loc[m],p,name) for name in ARMS} for k,m in masks.items()}
        res["conditions"][c]=dict(groups=groups,report=r,paired=paired_stats(r["arms"]))
        p.to_csv(out/f"{c}_predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    compact={c:dict(groups=v["groups"],paired=v["paired"],edge=v["report"]["edge"],
        arms={name:dict(any_alert=x["any_alert"],attack_episodes=x["attack_episodes"],heads=x["heads"],
            joint=x["joint"],violations=[k for k,y in x["constraints"].items() if y["false_alerts"]>y["limit"]])
            for name,x in v["report"]["arms"].items()}) for c,v in res["conditions"].items()}
    print("V20",json.dumps(compact,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","calibrate","evaluate","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=CONDITIONS)
    for k in ("input","model","evidence","calibration","previous"):p.add_argument("--"+k,type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="world":
        assert a.condition in CONDITIONS
        if split(a.seed)=="cal":assert a.condition==cal_condition(a.seed)
        mixed=a.condition=="combined"
        V8.generate(a.seed,a.out,profile(a.seed),memory_lifecycle=True,memory_lifetime_profile=lifetime(a.seed),
            save_edges=True,report_freeze=mixed,report_freeze_mode="partial" if mixed else "full",
            report_mixed=mixed,service_policy=True,service_policy_faults=mixed)
    elif a.mode=="calibrate":calibrate(a.input,a.model,a.evidence,a.previous,a.out)
    elif a.mode=="evaluate":evaluate(a.input,a.condition,a.model,a.evidence,a.previous,a.calibration,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
