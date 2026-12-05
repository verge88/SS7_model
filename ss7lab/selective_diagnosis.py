"""V17: bounded report warning persistence and selective cause abstention.
No model fitting. Offline synthetic observations only."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from . import hybrid_incidents as V8
from . import robust_incidents as V12
from . import degradation_evidence as V9
from . import report_consistency as V15
from . import partial_report_consistency as V16
from . import unseen_report_fault as V14
from . import incident_diagnosis as V3
from . import fault_diagnosis_health as V2
from . import fault_diagnosis as P

TEST=tuple(range(97201,97207))
CONDITIONS=V16.CONDITIONS
CAL=V12.CAL
META=V8.META
REPORT=V16.REPORT
ARMS=("v16","recent","selective")
assert not set(TEST)&set(V12.TRAIN+V12.CAL+V12.TEST+V14.TEST+V15.TEST+V16.TEST)
def profile(seed):return V8.PROFILES[TEST.index(seed)%3]
def lifetime(seed):return "standard" if TEST.index(seed)<3 else "long_tail"

def recent_evidence(d,w,k,r):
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
    hit=av&total(suspicious).ge(k)&(suspicious|shift(suspicious).fillna(False).astype(bool))
    a=np.empty(len(q),bool);b=np.empty(len(q),bool)
    a[order]=av.to_numpy();b[order]=hit.to_numpy()
    return a,b


def resolve(p,state,warn,selective):
    """Keep raw cause scores. Abstain on compromise where report warning
    makes its interpretation ambiguous, NOT because technical origin is proven.
    Other positive heads and all incident alarms are retained."""
    q={**p}
    withheld=p["compromise"]&warn if selective else np.zeros(len(state),bool)
    q["compromise"]=p["compromise"]&~withheld
    a=np.logical_or.reduce([q[h] for h in V3.ATTACKS])
    f=np.logical_or.reduce([q[h] for h in V8.CAUSES])
    any_alert=(state!=0)|warn
    q["any"]=p["any"]|warn|withheld
    z=np.where(a&f,3,np.where(a,2,np.where(f,1,np.where(any_alert,4,0))))
    assert np.array_equal(z!=0,any_alert)
    return q,z,withheld

def warnings(d,r):
    av,old=V15.evidence(d,**r["prior"])
    b,x=V16.evidence(d,**r["chosen"])
    c,y=recent_evidence(d,**r["chosen"])
    np.testing.assert_array_equal(b,c)
    assert not (y&~x).any()
    return old|x,old|y

def validate(root,model,evidence_dir,prior,out):
    d,cols,source=V12.read(root,CAL)
    p,state,exposure,hashes,cal=V15.frozen(d,model,evidence_dir,cols)
    for s in CAL:assert source[str(s)]["hashes"]==cal["source_cal"][str(s)]["hashes"]
    assert P.confusion(V2.any_label(d),state!=0)==cal["arms"]["retrained"]["metrics"]["any_alert"]
    r=json.loads((prior/"calibration.json").read_text())
    assert r["hashes"]==hashes and r["cal"]==list(CAL)
    assert r["test"]==list(V16.TEST)
    assert r["chosen"]==dict(w=5,k=2,r=.1) and r["prior"]==dict(w=3,relative_change=.1)
    old,new=warnings(d,r)
    res=dict(test=list(TEST),cal=list(CAL),hashes=hashes,prior_hash=V9.sha(prior/"calibration.json"),
        prior=r["prior"],chosen=r["chosen"],arms={})
    for name,w in (("v16",old),("recent",new),("selective",new)):
        q,z,h=resolve(p,state,w,name=="selective")
        checks=V15.checks(d,state,w)
        assert all(v["standalone_fp"]<=v["standalone_limit"] and v["union_fp"]<=v["union_limit"] for v in checks.values())
        res["arms"][name]=dict(checks=checks,metrics=V12.metrics(d,q,z,exposure),withheld=int(h.sum()))
    out.mkdir(parents=True,exist_ok=True)
    (out/"calibration.json").write_text(json.dumps(res,indent=2))
    print("CAL VERIFIED",flush=True)

def read(root,condition):
    ds=[];cols=None;source={}
    for seed in TEST:
        path=root/f"v17-{condition}-{seed}"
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


def post_mask(p,w=5):
    """Evaluation ONLY: first w intervals after a scheduled novel episode.
    Other incidents excluded by normal mask, overlaps counted once."""
    out=np.zeros(len(p),bool)
    for (s,n,_),q in p[p.fault.eq("report_freeze")].groupby(["seed","nid","fault_episode"]):
        end=q.t.max()
        out|=(p.seed.eq(s)&p.nid.eq(n)&p.t.gt(end)&p.t.le(end+w)).to_numpy()
    return out

def audit(p,warning,base,decision):
    normal=~V2.any_label(p);extra=normal&warning&(base==0)
    post=post_mask(p)
    return dict(extra_normal=int(extra.sum()),extra_post5=int((extra&post).sum()),
        extra_outside_post5=int((extra&~post).sum()),
        warning_normal=int((normal&warning).sum()),warning_known_attack=int((warning&P.labels(p,"attack")).sum()),
        warnings_outside_incident=int((normal&warning).sum()),
        normal_post5=int((normal&post).sum()))

def evaluate(root,condition,model,evidence_dir,calibration,out):
    d,cols,source=read(root,condition)
    p,state,exposure,hashes,_=V15.frozen(d,model,evidence_dir,cols)
    cr=calibration/"calibration.json";r=json.loads(cr.read_text())
    assert r["hashes"]==hashes and r["test"]==list(TEST)
    old,new=warnings(d,r)
    pred=d[META].copy();pred["actual_retention"]=d.actual_retention
    pred["base_decision"]=state
    pred["raw_compromise_alarm"]=p["compromise"]
    pred["physical_degradation"]=exposure
    res=dict(condition=condition,test=list(TEST),source=source,hashes=hashes,
        calibration_hash=V9.sha(cr),chosen=r["chosen"],arms={})
    for name,w in (("v16",old),("recent",new),("selective",new)):
        q,z,h=resolve(p,state,w,name=="selective")
        pred[name+"_decision"]=z;pred[name+"_warning"]=w;pred[name+"_withheld"]=h
        pred[name+"_attack"]=np.logical_or.reduce([q[k] for k in V3.ATTACKS])
        pred[name+"_fault"]=np.logical_or.reduce([q[k] for k in V8.CAUSES])
        res["arms"][name]=dict(metrics=V12.metrics(d,q,z,exposure),audit=audit(d,w,state,z),
            withheld_total=int(h.sum()),withheld_true_compromise=int((h&d.attack.eq("compromise").to_numpy()).sum()),
            withheld_novel=int((h&d.fault.eq("report_freeze").to_numpy()).sum()))
    assert res["arms"]["recent"]["metrics"]["any_alert"]==res["arms"]["selective"]["metrics"]["any_alert"]
    out.mkdir(parents=True,exist_ok=True)
    pred.to_csv(out/"predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("CONDITION",condition,flush=True)

def aggregate(root,out):
    ds=[root/f"v17-result-{c}" for c in CONDITIONS]
    rs=[json.loads((x/"summary.json").read_text()) for x in ds]
    ps=[pd.read_csv(x/"predictions.csv") for x in ds]
    for r in rs[1:]:
        for k in ("test","hashes","calibration_hash","chosen"):assert r[k]==rs[0][k]
    control,partial,intermittent=ps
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
        z={}
        for name in ARMS:
            tmp=q.copy();tmp["attack_alarm"]=q[name+"_attack"];tmp["known_fault_alarm"]=q[name+"_fault"]
            z[name]=V16.matched(partial.loc[novel],tmp,name)
        summary["conditions"][c]=dict(matched=z,arms=r["arms"])
        q.to_csv(out/f"{c}_predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    compact={c:{a:dict(matched=v["matched"][a],any_alert=x["metrics"]["any_alert"],
        attack_episodes=x["metrics"]["attack_episodes"],compromise=x["metrics"]["heads"]["compromise"],
        audit=x["audit"],withheld_total=x["withheld_total"],withheld_true_compromise=x["withheld_true_compromise"],
        withheld_novel=x["withheld_novel"],violations=[k for k,y in x["metrics"]["constraints"].items() if y["false_alerts"]>y["limit"]])
        for a,x in v["arms"].items()} for c,v in summary["conditions"].items()}
    print("V17",json.dumps(compact,indent=2),flush=True)

def retrospective(root,out):
    """Audit the prior observed excess, no new model selection."""
    res={}
    for c in CONDITIONS:
        p=pd.read_csv(root/f"{c}_predictions.csv")
        assert set(p.seed.unique())==set(V16.TEST)
        res[c]=audit(p,p.v16_warning.to_numpy(bool),p.base_decision.to_numpy(),p.v16_decision.to_numpy())
    out.mkdir(parents=True,exist_ok=True)
    (out/"v16_audit.json").write_text(json.dumps(res,indent=2))
    print("V16 AUDIT",json.dumps(res),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","validate","evaluate","aggregate","retrospective"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=CONDITIONS)
    for k in ("input","model","evidence","calibration","previous"):p.add_argument("--"+k,type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="world":
        assert a.seed in TEST and a.condition in CONDITIONS
        V8.generate(a.seed,a.out,profile(a.seed),memory_lifecycle=True,memory_lifetime_profile=lifetime(a.seed),
            report_freeze=a.condition!="control",report_freeze_mode="full" if a.condition=="control" else a.condition)
    elif a.mode=="validate":validate(a.input,a.model,a.evidence,a.previous,a.out)
    elif a.mode=="evaluate":evaluate(a.input,a.condition,a.model,a.evidence,a.calibration,a.out)
    elif a.mode=="retrospective":retrospective(a.input,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
