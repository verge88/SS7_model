"""V18: novel service configuration omissions and independent policy audit.
Frozen V17 decisions; no fitting or threshold selection."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from . import hybrid_incidents as V8
from . import robust_incidents as V12
from . import degradation_evidence as V9
from . import report_consistency as V15
from . import selective_diagnosis as V17
from . import unseen_report_fault as V14
from . import incident_diagnosis as V3
from . import fault_diagnosis_health as V2
from . import fault_diagnosis as P

TEST=tuple(range(98201,98207))
CONDITIONS=("control","service_config_fault")
META=V8.META
SOURCE=dict(v17_run=47501590803,v17_calibration=15924308967,
    v12_run=47393128882,v12_model=15875710525,v9_run=47380905403,v9_evidence=15864100892)
assert not set(TEST)&set(V12.TRAIN+V12.CAL+V12.TEST+V17.TEST)
def profile(seed):return V8.PROFILES[TEST.index(seed)%3]
def lifetime(seed):return "standard" if TEST.index(seed)<3 else "long_tail"

def policy_decision(a):
    """0 = no observed entries; 1 = sampled entries agree; 2 = mismatch.
    Agreement on a sample is not proof of full configuration validity."""
    assert a.observed.between(0,3).all()
    assert a.mismatch.between(0,a.observed).all()
    assert a.authorized_disabled.between(0,a.observed).all()
    return np.where(a.observed.eq(0),0,np.where(a.mismatch.gt(0),2,1))

def read(root,condition):
    ds=[];audits=[];cols=None;source={}
    for seed in TEST:
        path=root/f"v18-{condition}-{seed}"
        d=pd.read_pickle(path/"data.pkl");c=json.loads((path/"columns.json").read_text())
        m=json.loads((path/"transport.json").read_text());a=pd.read_csv(path/"service_policy.csv")
        assert len(c)==1227 and list(d.columns)==META+c
        assert d.seed.nunique()==a.seed.nunique()==1
        assert int(d.seed.iloc[0])==int(a.seed.iloc[0])==seed
        assert not d.duplicated(["seed","nid","t"]).any()
        assert not a.duplicated(["seed","nid","t"]).any()
        assert m["seed"]==seed and m["profile"]==profile(seed)
        assert m["memory_model"]["lifetime_profile"]==lifetime(seed)
        z=d[["seed","nid","t"]].merge(a,on=["seed","nid","t"],validate="one_to_one",how="left",sort=False)
        assert len(z)==len(d)==len(a) and z.observed.notna().all()
        novel=d.fault.eq("service_config_fault")
        if condition=="control":
            assert not novel.any()
            assert m["service_policy_model"]["unexpected_rejected"]==0
        else:
            assert d.loc[novel,"attack"].eq("normal").all()
            assert d.loc[novel,"fault_episode"].nunique()==8
            assert m["service_policy_model"]["unexpected_rejected"]>0
        if cols is None:cols=c
        assert c==cols
        ds.append(d);audits.append(z)
        source[str(seed)]=dict(background_digest=m["background_digest"],fault_episodes=m["fault_episodes"],
            policy=m["service_policy_model"],kie_wire_bytes=m["kie_wire_bytes"],
            probe_wire_bytes=m["probe_wire_bytes"],
            hashes={k:V9.sha(path/k) for k in ("data.pkl","columns.json","transport.json","service_policy.csv")})
    return pd.concat(ds,ignore_index=True),pd.concat(audits,ignore_index=True),cols,source

def evaluate(root,condition,model,evidence_dir,calibration,out):
    d,a,cols,source=read(root,condition)
    p,state,exposure,hashes,_=V15.frozen(d,model,evidence_dir,cols)
    cr=calibration/"calibration.json";r=json.loads(cr.read_text())
    assert r["hashes"]==hashes and r["test"]==list(V17.TEST)
    assert r["chosen"]==dict(w=5,k=2,r=.1) and r["prior"]==dict(w=3,relative_change=.1)
    _,warn=V17.warnings(d,r)
    q,base,withheld=V17.resolve(p,state,warn,True)
    obs=policy_decision(a);alarm=obs==2
    new=np.where((base==0)&alarm,4,base)
    assert np.array_equal(new[base!=0],base[base!=0])
    q2={**q,"any":q["any"]|alarm}
    pred=d[META].copy();pred["base_decision"]=base;pred["decision"]=new
    pred["attack_alarm"]=np.logical_or.reduce([q[h] for h in V3.ATTACKS])
    pred["known_fault_alarm"]=np.logical_or.reduce([q[h] for h in V8.CAUSES])
    pred["generic_alarm"]=q2["any"];pred["fresh_kie"]=(d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy()
    pred["policy_observed"]=a.observed;pred["policy_authorized_disabled"]=a.authorized_disabled
    pred["policy_mismatch"]=a.mismatch;pred["policy_state"]=obs;pred["policy_alarm"]=alarm
    pred["base_generic_alarm"]=q["any"]
    for h in V8.HEADS:pred[h+"_alarm"]=q2[h]
    y=d.fault.eq("service_config_fault").to_numpy()
    authorized=a.authorized_disabled.gt(0).to_numpy()
    res=dict(source=SOURCE,source_worlds=source,condition=condition,test=list(TEST),
        hashes=hashes,calibration_hash=V9.sha(cr),
        base_metrics=V12.metrics(d,q,base,exposure),
        augmented_metrics=V12.metrics(d,q2,new,exposure),
        policy=dict(confusion=P.confusion(y,alarm),missing=int((obs==0).sum()),
            missing_fault=int((y&(obs==0)).sum()),
            sampled_agreement_on_fault=int((y&(obs==1)).sum()),
            authorized_observed=int(authorized.sum()),
            authorized_without_fault_warnings=int((authorized&~y&alarm).sum()),
            additional_true=int(((base==0)&alarm&V2.any_label(d)).sum()),
            additional_normal=int(((base==0)&alarm&~V2.any_label(d)).sum())))
    out.mkdir(parents=True,exist_ok=True)
    pred.to_csv(out/"predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("CONDITION",condition,json.dumps(res["policy"]),flush=True)

def aggregate(root,out):
    ds=[root/f"v18-result-{c}" for c in CONDITIONS]
    rs=[json.loads((x/"summary.json").read_text()) for x in ds]
    ps=[pd.read_csv(x/"predictions.csv") for x in ds]
    for k in ("source","test","hashes","calibration_hash"):assert rs[0][k]==rs[1][k],k
    control,fault=ps;novel=fault.fault.eq("service_config_fault")
    common=[k for k in META if k not in ("fault","fault_episode")]
    pd.testing.assert_frame_equal(control[common],fault[common],check_exact=True)
    assert control.loc[novel,"fault"].eq("none").all()
    pd.testing.assert_frame_equal(control.loc[~novel,META],fault.loc[~novel,META],check_exact=True)
    for seed in TEST:
        a,b=[r["source_worlds"][str(seed)] for r in rs]
        assert a["background_digest"]==b["background_digest"]
        assert a["fault_episodes"]==[x for x in b["fault_episodes"] if x["kind"]!="service_config_fault"]
    out.mkdir(parents=True,exist_ok=True)
    summary=dict(test=list(TEST),source=SOURCE,conditions={})
    for c,r,p in zip(CONDITIONS,rs,ps):
        z={};base=p.copy();base["decision"]=base.base_decision
        base["any_alarm"]=base["generic_alarm"]=base.base_generic_alarm
        ev=p.copy();ev["decision"]=np.where(p.policy_alarm,4,0)
        ev["attack_alarm"]=ev["known_fault_alarm"]=False
        for name,frame in (("base",base),("augmented",p),("policy",ev)):
            ep=pd.DataFrame(V14.episode_summary(fault.loc[novel],frame))
            q=V14.window_summary(frame.loc[novel])
            q["episodes"]={k:int(ep[k+"_detected"].sum()) for k in ("any","unknown","attack","known_fault")}
            q["total_episodes"]=len(ep)
            if name=="policy":q={k:q[k] for k in ("windows","any_alert","no_alert","episodes","total_episodes")}
            z[name]=q
            ep.to_csv(out/f"{c}_{name}_episodes.csv",index=False)
        summary["conditions"][c]=dict(matched=z,report=r)
        p.to_csv(out/f"{c}_predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    compact={c:dict(matched=v["matched"],policy=v["report"]["policy"],
        base_any=v["report"]["base_metrics"]["any_alert"],
        augmented_any=v["report"]["augmented_metrics"]["any_alert"],
        policy_totals={k:sum(x["policy"][k] for x in v["report"]["source_worlds"].values())
            for k in ("attempted","rejected","authorized_rejected","unexpected_rejected")})
        for c,v in summary["conditions"].items()}
    print("V18",json.dumps(compact,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","evaluate","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=CONDITIONS)
    for k in ("input","model","evidence","calibration"):p.add_argument("--"+k,type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="world":
        assert a.seed in TEST and a.condition in CONDITIONS
        V8.generate(a.seed,a.out,profile(a.seed),memory_lifecycle=True,memory_lifetime_profile=lifetime(a.seed),
            service_policy=True,service_policy_faults=a.condition=="service_config_fault")
    elif a.mode=="evaluate":evaluate(a.input,a.condition,a.model,a.evidence,a.calibration,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
