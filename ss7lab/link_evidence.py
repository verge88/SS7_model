"""V13: edge-level reachability evidence with explicit observation uncertainty.

Frozen V12 cause model; no training or calibration in this experiment.
Only the new edge decision channel is subjected to additional reporting gaps.
All observations and fault labels come from the offline simulator.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import hybrid_incidents as V8
from . import degradation_evidence as V9
from . import robust_incidents as V12
from . import fault_diagnosis as P
from .network import Topology

TEST=tuple(range(93201,93207))
SOURCE=dict(model_run=47393128882,model_artifact=15875710525,
            evidence_run=47380905403,evidence_artifact=15864100892)
assert not set(TEST)&set(V12.TRAIN+V12.CAL+V12.TEST)
# 0 = insufficient or conflicting evidence; 1 = bidirectional reachability
# demonstrated; 2 = complete failure of sufficiently observed probes.
UNKNOWN,REACHABLE,UNREACHABLE=0,1,2
COUNTS=["sent_uv","ok_uv","sent_vu","ok_vu"]

def profile(seed):return V8.PROFILES[TEST.index(seed)%3]
def condition(seed):return "standard" if TEST.index(seed)<3 else "long_tail"

def validate_edges(e):
    assert not e.duplicated(["seed","u","v","t"]).any()
    assert (e.u<e.v).all()
    for s,k in (("sent_uv","ok_uv"),("sent_vu","ok_vu")):
        assert e[s].between(0,3).all() and e[k].between(0,3).all()
        assert (e[k]<=e[s]).all()

def observe(e):
    """No label/failed field needed to produce the evidence states."""
    e=e.sort_values(["seed","u","v","t"]).reset_index(drop=True).copy()
    validate_edges(e)
    observed=e.sent_uv.ge(2)&e.sent_vu.ge(2)
    down=observed&e.ok_uv.eq(0)&e.ok_vu.eq(0)
    up=e.ok_uv.gt(0)&e.ok_vu.gt(0)
    assert not (up&down).any()
    e["state"]=np.where(down,UNREACHABLE,np.where(up,REACHABLE,UNKNOWN))
    # Confirmation: current interval must itself show failure, and at least
    # one of the previous two contiguous intervals must also show failure.
    # Gaps break history; missing evidence is never a successful probe.
    e["confirmed"]=False
    for _,q in e.groupby(["seed","u","v"],sort=False):
        t=q.t.to_numpy();a=q.state.eq(UNREACHABLE).to_numpy()
        hit=np.zeros(len(q),bool)
        hit[1:]=a[1:]&a[:-1]&(t[1:]-t[:-1]==1)
        if len(q)>2:hit[2:]|=a[2:]&a[:-2]&(t[2:]-t[1:-1]==1)&(t[1:-1]-t[:-2]==1)
        e.loc[q.index,"confirmed"]=hit
    return e

def burst_mask(e):
    """Independent synthetic correlated reporting losses, not link outages.
    Both directions are hidden for 3--8 consecutive windows.
    Actual probe traffic, node features and other observations stay unchanged.
    """
    e=e.sort_values(["seed","u","v","t"]).reset_index(drop=True).copy()
    masked=np.zeros(len(e),bool)
    for (seed,u,v),q in e.groupby(["seed","u","v"],sort=False):
        r=np.random.default_rng(np.random.SeedSequence([int(seed),930201,int(u),int(v)]))
        end=-1
        for idx,t in zip(q.index,q.t):
            if t>=end and r.random()<.015:end=t+int(r.integers(3,9))
            if t<end:masked[idx]=True
    e["extra_missing"]=masked
    e.loc[masked,COUNTS]=0
    return e

def edge_metrics(e):
    y=e.failed.eq(1).to_numpy();raw=e.state.eq(UNREACHABLE).to_numpy()
    conf=e.confirmed.to_numpy(bool);up=e.state.eq(REACHABLE).to_numpy()
    known=e.state.ne(UNKNOWN).to_numpy()
    return dict(raw=P.confusion(y,raw),confirmed=P.confusion(y,conf),
        known=int(known.sum()),unknown=int((~known).sum()),
        failed_unknown=int((y&~known).sum()),failed_reachable=int((y&up).sum()),
        observed_only=P.confusion(y[known],raw[known]),
        extra_missing=int(e.extra_missing.sum()))

def episodes(e,d):
    """Map scheduled node fault to physical edge only for evaluation.
    Opposite endpoint is not a second technical cause. A physical edge may
    be affected by more than one scheduled episode; report both definitions.
    """
    by={(int(s),int(u),int(v)):q.set_index("t") for (s,u,v),q in e.groupby(["seed","u","v"])}
    rows=[]
    for (seed,node,ep),q in d[d.fault.eq("link_failure")].groupby(["seed","nid","fault_episode"]):
        topo=Topology(int(seed));u,v=sorted((int(node),min(topo.adj[int(node)])))
        t=q.t.to_numpy();z=by[int(seed),u,v].loc[t].sort_index()
        assert z.failed.eq(1).all()
        row=dict(seed=int(seed),node=int(node),episode=int(ep),u=u,v=v,
            windows=len(z),unknown=int(z.state.eq(UNKNOWN).sum()))
        for name,alarm in (("raw",z.state.eq(UNREACHABLE)),("confirmed",z.confirmed)):
            hit=z.index[alarm]
            row[name+"_detected"]=bool(len(hit))
            row[name+"_delay_windows"]=int(hit[0]-z.index[0]) if len(hit) else None
        rows.append(row)
    # Unique contiguous physically failed edge episodes (no target duplication).
    physical=[]
    for (s,u,v),q in e.groupby(["seed","u","v"],sort=False):
        q=q[q.failed.eq(1)]
        for _,z in q.groupby(q.t.diff().ne(1).cumsum()):
            hit=z.loc[z.confirmed,"t"]
            physical.append(dict(seed=int(s),u=int(u),v=int(v),start=int(z.t.iloc[0]),
                windows=len(z),detected=bool(len(hit)),
                delay_windows=int(hit.iloc[0]-z.t.iloc[0]) if len(hit) else None))
    return rows,physical

def read(root):
    ds=[];es=[];cols=None;source={}
    for seed in TEST:
        p=root/str(seed)
        d=pd.read_pickle(p/"data.pkl");e=pd.read_csv(p/"edges.csv")
        c=json.loads((p/"columns.json").read_text())
        m=json.loads((p/"transport.json").read_text())
        assert len(c)==1227 and list(d.columns)==V8.META+c
        assert d.seed.nunique()==e.seed.nunique()==1
        assert int(d.seed.iloc[0])==int(e.seed.iloc[0])==seed
        assert m["seed"]==seed and m["profile"]==profile(seed)
        assert m["memory_model"]["lifetime_profile"]==condition(seed)
        validate_edges(e)
        if cols is None:cols=c
        assert c==cols
        ds.append(d);es.append(e)
        source[str(seed)]=dict(profile=profile(seed),condition=condition(seed),
            hashes={k:V9.sha(p/k) for k in ("data.pkl","columns.json","transport.json","edges.csv")},
            probe_wire_bytes=m["probe_wire_bytes"],kie_wire_bytes=m["kie_wire_bytes"],
            probe_max_util=m["probe_max_util"])
    return pd.concat(ds,ignore_index=True),pd.concat(es,ignore_index=True),cols,source

def evaluate(root,model_dir,evidence_dir,out):
    d,e,cols,source=read(root)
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
    out.mkdir(parents=True,exist_ok=True)
    res=dict(source=SOURCE,source_worlds=source,test=list(TEST),
             frozen_v12=V12.metrics(d,p,state,alarm),conditions={})
    pred=d[V8.META].copy();pred["v12_decision"]=state
    pred["v12_link_alarm"]=p["link_failure"]
    pred["v12_link_score"]=scores["link_failure"]
    pred.to_csv(out/"node_predictions.csv",index=False)
    hgb=pd.DataFrame(P.episode_detection(d,p["link_failure"],"link_failure"))
    for name in ("standard_observation","bursty_missing"):
        x=e.assign(extra_missing=False) if name=="standard_observation" else burst_mask(e)
        z=observe(x)
        if name=="standard_observation":
            np.testing.assert_array_equal(z.state.eq(UNREACHABLE),z.alarm.eq(1))
        rows,physical=episodes(z,d)
        r=pd.DataFrame(rows).merge(hgb,on=["seed","node","episode"],validate="one_to_one")
        assert len(r)==len(hgb)==len(rows)
        r.rename(columns={"detected":"hgb_detected","delay_windows":"hgb_delay_windows"},inplace=True)
        for k in ("raw","confirmed","hgb"):
            assert r[k+"_detected"].notna().all()
        phys=pd.DataFrame(physical)
        # Measure localization at the edge, not artificial assignment of
        # edge failure to either incident's target node.
        s=edge_metrics(z)
        s["scheduled_episodes"]=dict(total=len(r),raw=int(r.raw_detected.sum()),
            confirmed=int(r.confirmed_detected.sum()),hgb=int(r.hgb_detected.sum()),
            confirmed_median_delay_windows=float(r.confirmed_delay_windows.median()) if r.confirmed_detected.any() else None)
        s["unique_edge_episodes"]=dict(total=len(phys),detected=int(phys.detected.sum()))
        s["by_seed"]={str(int(seed)):edge_metrics(q) for seed,q in z.groupby("seed")}
        s["hgb_missed_but_edge_confirmed"]=int((~r.hgb_detected&r.confirmed_detected).sum())
        res["conditions"][name]=s
        z.to_csv(out/(name+"_edges.csv"),index=False)
        r.to_csv(out/(name+"_scheduled_episodes.csv"),index=False)
        phys.to_csv(out/(name+"_physical_episodes.csv"),index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print("V13",json.dumps(dict(frozen_v12_link=res["frozen_v12"]["heads"]["link_failure"],
        frozen_v12_any=res["frozen_v12"]["any_alert"],conditions=res["conditions"]),indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","evaluate"),required=True)
    p.add_argument("--seed",type=int)
    for k in ("input","model","evidence"):p.add_argument("--"+k,type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="world":
        assert a.seed in TEST
        V8.generate(a.seed,a.out,profile(a.seed),memory_lifecycle=True,
                    memory_lifetime_profile=condition(a.seed),save_edges=True)
    else:evaluate(a.input,a.model,a.evidence,a.out)
if __name__=="__main__":main()
