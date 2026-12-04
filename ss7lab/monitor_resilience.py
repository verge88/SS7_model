"""V10: frozen model resilience to loss of external observations.

Paired feature-availability interventions, not a physical attack or new
network mechanism. No model fitting, threshold adjustment or test selection.
A distinct monitoring-insufficient state is not counted as an incident alarm.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import hybrid_incidents as V8
from . import degradation_evidence as V9
from . import fault_diagnosis as P
from . import fault_diagnosis_health as V2
from . import incident_diagnosis as V3
from . import incident_allocation as A
from . import detectors as D

TEST=(90201,90202,90203,90204,90205,90206)
assert not set(TEST)&set(V8.TRAIN+V8.CAL+V8.TEST+V9.TEST)
ORDER=["neither","fault_only","attack_only","both","unknown_incident","insufficient_monitoring"]
COVERAGE=("health_probe_coverage","health_proc_valid","health_worker_coverage",
          "health_mem_valid","health_route_audit_coverage","health_route_stats_valid",
          "health_edge_coverage")
ZERO=COVERAGE+("health_edge_observed","health_edge_down")

def blackout_plan(d):
    """Fixed 2x15-minute global and 2x15-minute random half-node gaps/world.
    All placements independent of labels, scores and traffic."""
    mask=np.zeros(len(d),bool);plans=[]
    for seed in sorted(d.seed.unique()):
        own=d.seed.eq(seed).to_numpy()
        nodes=sorted(d.loc[own,"nid"].unique())
        rng=np.random.default_rng(np.random.SeedSequence([int(seed),900100]))
        # Disjoint time bands; 30 completed windows in each.
        for band,mode in ((100,"global"),(240,"partial"),(380,"global"),(520,"partial")):
            start=band+int(rng.integers(0,40));stop=start+30
            target=nodes if mode=="global" else sorted(rng.choice(nodes,max(1,len(nodes)//2),replace=False))
            ix=own&d.t.ge(start).to_numpy()&d.t.lt(stop).to_numpy()&d.nid.isin(target).to_numpy()
            mask|=ix
            plans.append(dict(seed=int(seed),start=start,stop=stop,mode=mode,nodes=[int(n) for n in target],rows=int(ix.sum())))
    return mask,plans

def groups(d):
    return (d.seed.ne(d.seed.shift())|d.nid.ne(d.nid.shift())|d.t.ne(d.t.shift()+1)).cumsum()

def history(d):
    """Recreate all external-observer temporal transforms in V8.
    Current or past missing observations stay missing; no forward fill."""
    g=groups(d);out={}
    for c in ("health_proc_busy_per_message","health_proc_queue_per_message"):
        old=d[c].groupby(g).transform(lambda s:s.shift(1).rolling(10,min_periods=5).median())
        out[c+"_delta10"]=d[c]-old
    out["health_worker_recent_failure"]=(1-d.health_worker_success).groupby(g).transform(lambda s:s.rolling(5,min_periods=3).mean())
    pressure=d.health_mem_pressure
    for w in (5,15,30):
        past=pressure.groupby(g).transform(lambda s:s.shift(1).rolling(w,min_periods=max(3,w//2)).median())
        out["health_mem_delta"+str(w)]=pressure-past
    out["health_mem_recent_reject"]=d.health_mem_reject_ratio.groupby(g).transform(lambda s:s.rolling(5,min_periods=3).mean())
    for k in ("mismatch","reject_ratio"):
        out["health_route_recent_"+k]=d["health_route_"+k].groupby(g).transform(lambda s:s.rolling(5,min_periods=3).mean())
    return out

def mask_health(d,mask):
    q=d.copy()
    cols=[c for c in q if c.startswith("health_")]
    assert len(cols)==38
    assert set(ZERO)<=set(cols)
    # Preserve topology count: it is known even without a received observation.
    lost=[c for c in cols if c!="health_edge_count"]
    q.loc[mask,lost]=np.nan
    q.loc[mask,list(ZERO)]=0.
    # The original historical features would leak observations lost during
    # blackout into recovery. Recompute only the causally affected region.
    g=groups(q)
    affected=pd.Series(mask,index=q.index).groupby(g).transform(lambda s:s.rolling(31,min_periods=1).max()).gt(0).to_numpy()
    for c,s in history(q).items():
        q.loc[affected,c]=s.loc[affected].astype(q[c].dtype)
        q.loc[mask,c]=np.nan
    assert q.loc[mask,lost].drop(columns=list(ZERO)).isna().all().all()
    assert q.loc[mask,list(ZERO)].eq(0).all().all()
    return q

def has_external(d):
    return d[list(COVERAGE)].gt(0).any(axis=1).to_numpy()

def policy(raw_state,raw_p,kie_state,kie_p,external,fresh):
    """Switch only when no external source is available; require a fresh KIE.
    A positive from stale/missing-only evidence is not asserted as a cause."""
    fallback=~external&fresh
    insufficient=~external&~fresh
    state=np.where(insufficient,5,np.where(fallback,kie_state,raw_state))
    p={h:np.where(insufficient,False,np.where(fallback,kie_p[h],raw_p[h])) for h in raw_p}
    return p,state

def full(d,b,models,cal):
    p,state=V9.frozen(d,b)
    score=V9.score(d,models,"pooled")
    evidence=score>cal["thresholds"]["pooled"]
    state=np.where((state==0)&evidence,4,state)
    return p,state,evidence

def metrics(d,p,state,mask):
    a=P.labels(d,"attack");f=d.fault.ne("none").to_numpy()
    y=a|f;alarm=(state>0)&(state<5);abstain=state==5
    aa=np.logical_or.reduce([p[h] for h in V3.ATTACKS])
    ff=np.logical_or.reduce([p[h] for h in V8.CAUSES])
    true=2*a.astype(int)+f.astype(int)
    res=dict(any_alert=P.confusion(y,alarm),attack=P.confusion(a,aa),fault=P.confusion(f,ff),
        insufficient=dict(total=int(abstain.sum()),incident=int((abstain&y).sum()),normal=int((abstain&~y).sum())),
        joint=pd.crosstab(true,state).reindex(index=range(4),columns=range(6),fill_value=0).to_numpy().tolist(),
        constraints=A.report_constraints(d,p,V8.CAUSES),strata={},by_seed={},heads={})
    # Any-channel normal budget includes the physical V9 extension, which is
    # not contained in A.report_constraints.
    for seed in sorted(d.seed.unique()):
        ix=d.seed.eq(seed).to_numpy()
        res["by_seed"][str(seed)]=P.confusion(y[ix],alarm[ix])
    for name,ix in (("blackout",mask),("unmasked",~mask)):
        res["strata"][name]=dict(any_alert=P.confusion(y[ix],alarm[ix]),
            attack=P.confusion(a[ix],aa[ix]),fault=P.confusion(f[ix],ff[ix]),
            insufficient=int((ix&abstain).sum()),incident_insufficient=int((ix&abstain&y).sum()))
    for h in V3.ATTACKS+V8.CAUSES:
        y_h,ids,end,total=A.episode_index(d,h)
        hit=end[p[h][end]&p[h][end-1]&p[h][end-2]]
        res["heads"][h]=dict(test=P.confusion(y_h,p[h]),episodes=total,detected=int(len(np.unique(ids[hit]))))
    ep=P.episode_detection(d,aa,"attack")
    res["attack_episodes"]=dict(episodes=len(ep),detected=sum(x["detected"] for x in ep))
    return res

def evaluate(root,health,kie,calibration,out):
    d,cols=V8.read(root,TEST)
    assert d[["seed","nid","t"]].equals(d[["seed","nid","t"]].sort_values(["seed","nid","t"]).reset_index(drop=True))
    cal=json.loads((calibration/"calibration.json").read_text())
    assert cal["source_model_sha256"]==V9.sha(health/"models.joblib")
    assert cal["evidence_sha256"]==V9.sha(calibration/"evidence.joblib")
    assert cal["train"]==list(V8.TRAIN) and cal["cal"]==list(V8.CAL)
    b=joblib.load(health/"models.joblib")
    k=joblib.load(kie/"models.joblib")
    kmeta=json.loads((kie/"summary.json").read_text())
    assert kmeta["train"]==list(V8.TRAIN) and kmeta["cal"]==list(V8.CAL)
    assert b["features"]==cols and k["features"]==cols[:1181]
    assert k["thresholds"]["hybrid"]==kmeta["arms"]["kie_hybrid"]["thresholds"]
    models=joblib.load(calibration/"evidence.joblib")
    mask,plan=blackout_plan(d)
    q=mask_health(d,mask)
    external=has_external(q);fresh=q.kie_received.eq(1).to_numpy()&q.kie_age.eq(0).to_numpy()
    assert not external[mask].any()
    # KIE features and metadata do not change; both models are frozen.
    pd.testing.assert_frame_equal(d[V8.META+cols[:1181]],q[V8.META+cols[:1181]],check_exact=True)
    cp,cs,ce=full(d,b,models,cal)
    rp,rs,re=full(q,b,models,cal)
    kp,ks=V9.frozen(d,k)
    gp,gs=policy(rs,rp,ks,kp,external,fresh)
    assert not re[mask].any()
    assert np.array_equal(gs[external],rs[external])
    res=dict(test=list(TEST),profiles={str(s):V8.PROFILES[TEST.index(s)%3] for s in TEST},
        source=dict(v8_run=47374831858,health_artifact=15863566463,kie_artifact=15862264979,
            v9_run=47380905403,calibration_artifact=15864100892,
            health_sha=V9.sha(health/"models.joblib"),kie_sha=V9.sha(kie/"models.joblib"),
            evidence_sha=V9.sha(calibration/"evidence.joblib")),
        decision_order=ORDER,truth_order=ORDER[:4],rows=len(d),blackout_rows=int(mask.sum()),
        missing_external=int((~external).sum()),fallback_rows=int((~external&fresh).sum()),
        insufficient_rows=int((~external&~fresh).sum()),plan=plan,arms={})
    pred=d[V8.META].copy();pred["injected_blackout"]=mask;pred["external_available"]=external;pred["kie_fresh"]=fresh
    for name,p,state in (("clean_v9",cp,cs),("blackout_v9",rp,rs),("blackout_fallback",gp,gs),("kie_only",kp,ks)):
        res["arms"][name]=metrics(d,p,state,mask)
        pred[name+"_decision"]=state
        for h in V8.HEADS:pred[name+"_"+h+"_alarm"]=p[h]
    pred["clean_processor_evidence"]=ce;pred["blackout_processor_evidence"]=re
    out.mkdir(parents=True,exist_ok=True)
    pred.to_csv(out/"predictions.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("V10",json.dumps(res,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    p.add_argument("--input",type=Path);p.add_argument("--health",type=Path)
    p.add_argument("--kie",type=Path);p.add_argument("--calibration",type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.seed is not None:
        assert a.seed in TEST
        V8.generate(a.seed,a.out,V8.PROFILES[TEST.index(a.seed)%3])
    else:evaluate(a.input,a.health,a.kie,a.calibration,a.out)
if __name__=="__main__":main()
