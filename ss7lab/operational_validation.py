"""V21: operational notification replay of immutable V20 held-out predictions.

No retraining, threshold selection or new simulation. Offline retrospective
evaluation, not a fresh independent test. No label used by notification logic.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from . import final_calibration as V20
from . import hybrid_incidents as V8
from . import incident_diagnosis as V3
from . import degradation_evidence as V9
from . import fault_diagnosis_health as V2
from . import fault_diagnosis as P
from . import detectors as D

PERSIST=3
COOLDOWN=20
DT=30
SOURCE=dict(run=47504997955,artifact=15927080208,calibration=15926760678)
assert PERSIST==D.PERSIST and COOLDOWN==D.COOLDOWN
POLICIES=("any_union","same_channel")

def confirm(d,x):
    """Three consecutive valid timestamps, within the same seed and node.
    Boolean input aligned with rows; never use labels or future values."""
    x=np.asarray(x,bool)
    assert len(x)==len(d) and not d.duplicated(["seed","nid","t"]).any()
    assert d[["seed","nid","t"]].equals(d[["seed","nid","t"]].sort_values(["seed","nid","t"]))
    out=np.zeros(len(d),bool)
    t=d.t.to_numpy();s=d.seed.to_numpy();n=d.nid.to_numpy()
    out[2:]=x[2:]&x[1:-1]&x[:-2]&(s[2:]==s[:-2])&(n[2:]==n[:-2])&(t[2:]-t[1:-1]==1)&(t[1:-1]-t[:-2]==1)
    return out

def notify(d,eligible):
    """One shared node cooldown (600 seconds), repeated notifications allowed
    after cooldown if still confirmed. Missing windows break confirmation,
    not wall-clock cooldown. Independent seeds never share state."""
    eligible=np.asarray(eligible,bool)
    out=np.zeros(len(d),bool);last={}
    ss=d.seed.to_numpy();nn=d.nid.to_numpy();tt=d.t.to_numpy()
    for i in np.flatnonzero(eligible):
        key=(ss[i],nn[i]);t=int(tt[i])
        if t-last.get(key,-100000)>=COOLDOWN:
            out[i]=True;last[key]=t
    assert not (out&~eligible).any()
    return out

def operational(d,arm,policy):
    raw=d[arm+"_decision"].ne(0).to_numpy()
    # Saved generic head already includes fixed physical/report/policy
    # evidence. It is an aggregate, not a separable raw HGB generic score.
    heads={h:confirm(d,d[arm+"_"+h]) for h in V8.HEADS}
    heads["report_evidence"]=confirm(d,d.report_warning)
    heads["policy_evidence"]=confirm(d,d.policy_warning)
    heads["processor_exposure"]=confirm(d,d[arm+"_physical"])
    union=confirm(d,raw)
    same=np.logical_or.reduce(list(heads.values()))
    assert not (same&~union).any()
    eligible=union if policy=="any_union" else same
    sent=notify(d,eligible)
    return raw,eligible,sent,heads

def episode_rows(d,eligible,sent,heads):
    """For each scheduled attack/fault episode, count an alert only if
    its last 3 windows are inside that episode. A mixed event may cover
    both labels. Cause/evidence attribution evaluated separately."""
    rows=[]
    for field,key,negative in (("attack","episode","normal"),("fault","fault_episode","none")):
        for (s,n,ep,h),g in d[d[field].ne(negative)].groupby(["seed","nid",key,field]):
            ix=g.index.to_numpy();t=g.t.to_numpy()
            inside=np.zeros(len(ix),bool)
            inside[2:]=(t[2:]-t[1:-1]==1)&(t[1:-1]-t[:-2]==1)
            valid=ix[inside];possible=valid[eligible[valid]];hit=valid[sent[valid]]
            evidence_name={"report_freeze":"report_evidence","service_config_fault":"policy_evidence"}.get(h,h)
            typed=hit[heads[evidence_name][hit]] if evidence_name in heads else np.array([],int)
            rows.append(dict(seed=int(s),node=int(n),episode=int(ep),family=field,kind=h,
                windows=len(ix),eligible=bool(len(possible)),notified=bool(len(hit)),
                typed_notified=bool(len(typed)),typed_semantics="evidence" if h in ("report_freeze","service_config_fault") else "class",
                delay_windows=int(d.t.iloc[hit[0]]-t[0]) if len(hit) else None))
    return pd.DataFrame(rows)

def summarize(d,arm,policy):
    raw,eligible,sent,heads=operational(d,arm,policy)
    abnormal=V2.any_label(d)
    ep=episode_rows(d,eligible,sent,heads)
    # Strict event support: any single attack or technical episode covering
    # the complete 3-window confirmation block, not just label at dispatch.
    stable=np.zeros(len(d),bool)
    for col,key,negative in (("attack","episode","normal"),("fault","fault_episode","none")):
        ids=d[key].to_numpy();k=d[col].to_numpy()
        v=confirm(d,d[col].ne(negative))
        v[2:]&=(ids[2:]==ids[1:-1])&(ids[1:-1]==ids[:-2])&(k[2:]==k[1:-1])&(k[1:-1]==k[:-2])
        stable|=v
    unsupported=sent&~stable
    events=d.loc[sent,V8.META].copy()
    events["normal_at_dispatch"]=~abnormal[sent]
    events["unsupported_3_windows"]=unsupported[sent]
    events["confirmed_channels"]=[";".join(k for k,a in heads.items() if a[i]) for i in np.flatnonzero(sent)]
    by_seed={}
    for s,g in d.groupby("seed"):
        i=g.index.to_numpy()
        # Actual observed horizon; 40 warm-up windows excluded.
        days=g.t.nunique()*DT/86400
        assert days>0
        e=ep[ep.seed.eq(s)]
        by_seed[str(int(s))]=dict(observed_days=days,raw_normal=int((raw[i]&~abnormal[i]).sum()),
            notifications=int(sent[i].sum()),normal_notifications=int((sent[i]&~abnormal[i]).sum()),
            unsupported_notifications=int(unsupported[i].sum()),
            episodes=len(e),notified_episodes=int(e.notified.sum()))
    days=sum(z["observed_days"] for z in by_seed.values())
    kinds={}
    for (family,h),g in ep.groupby(["family","kind"]):
        delay=g.loc[g.notified,"delay_windows"]
        kinds[family+":"+h]=dict(total=len(g),eligible=int(g.eligible.sum()),notified=int(g.notified.sum()),
            typed_notified=int(g.typed_notified.sum()),typed_semantics=g.typed_semantics.iloc[0],
            median_delay_windows=float(delay.median()) if len(delay) else None)
    res=dict(raw=P.confusion(abnormal,raw),eligible_windows=int(eligible.sum()),notifications=int(sent.sum()),
        normal_notifications=int((sent&~abnormal).sum()),unsupported_notifications=int(unsupported.sum()),
        monitored_world_days=days,raw_normal_per_day=int((raw&~abnormal).sum())/days,
        normal_notifications_per_day=int((sent&~abnormal).sum())/days,
        unsupported_notifications_per_day=int(unsupported.sum())/days,
        by_seed=by_seed,by_kind=kinds)
    return res,events,ep

def overhead(report):
    """Measured simulated wire bytes only: excludes independent local
    instrumentation transport, feature extraction, CPU and real deployment."""
    world_hours=6*len(report["source"])
    kie=sum(z["kie_wire_bytes"] for z in report["source"].values())
    probe=sum(z["probe_wire_bytes"] for z in report["source"].values())
    return dict(world_hours=world_hours,kie_bytes=kie,probe_bytes=probe,
        probe_over_kie=probe/kie if kie else None,kie_MB_per_world_hour=kie/1e6/world_hours,
        probe_MB_per_world_hour=probe/1e6/world_hours,batch_inference_seconds=report["inference_seconds"],
        batch_rows=report["rows"])

def run(root,calibration,out):
    summary_path=root/"summary.json";cp=calibration/"calibration.json"
    old=json.loads(summary_path.read_text());cal=json.loads(cp.read_text())
    assert old["cal"]==cal["cal"]==list(V20.CAL) and old["test"]==cal["test"]==list(V20.TEST)
    out.mkdir(parents=True,exist_ok=True)
    res=dict(source=SOURCE,summary_sha256=V9.sha(summary_path),calibration_sha256=V9.sha(cp),
        persistence=PERSIST,cooldown=COOLDOWN,conditions={})
    table=[]
    for condition in V20.CONDITIONS:
        report=old["conditions"][condition]["report"]
        assert report["calibration_hash"]==res["calibration_sha256"] and report["hashes"]==cal["hashes"]
        path=root/f"{condition}_predictions.csv";d=pd.read_csv(path).sort_values(["seed","nid","t"]).reset_index(drop=True)
        assert sorted(d.seed.unique())==list(V20.TEST) and len(d)==report["rows"]
        item=dict(predictions_sha256=V9.sha(path),wire_overhead=overhead(report),edge=report["edge"],arms={})
        for arm in V20.ARMS:
            item["arms"][arm]={}
            for policy in POLICIES:
                z,events,ep=summarize(d,arm,policy)
                assert z["raw"]==report["arms"][arm]["any_alert"]
                item["arms"][arm][policy]=z
                prefix=f"{condition}_{arm}_{policy}"
                events.to_csv(out/(prefix+"_notifications.csv"),index=False)
                ep.to_csv(out/(prefix+"_episodes.csv"),index=False)
                for kind,x in z["by_kind"].items():table.append(dict(condition=condition,arm=arm,policy=policy,kind=kind,**x))
        res["conditions"][condition]=item
    pd.DataFrame(table).to_csv(out/"episode_table.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    lines=["# V21 operational replay (V20 test, no new data)","",
        "| Condition | Thresholds | Confirmation | Raw normal | Notifications | Normal notifications | Unsupported notifications | Unsupported/day |",
        "|---|---|---|---:|---:|---:|---:|---:|"]
    for c,v in res["conditions"].items():
        for arm,pols in v["arms"].items():
            for policy,z in pols.items():
                lines.append(f"| {c} | {arm} | {policy} | {z['raw']['fp']} | {z['notifications']} | {z['normal_notifications']} | {z['unsupported_notifications']} | {z['unsupported_notifications_per_day']:.3f} |")
    lines+=["","Rates use actual observed time after warm-up; extrapolation to a 24h day is descriptive.",
        "Unsupported means no single scheduled incident covers the entire 3-window block; target-only labels may omit collateral effects.",
        "A notification can cover overlapping episodes; typed evidence is not proof of cause. Edge metrics stay separate.",
        "Wire bytes include KIE and active probes only; external telemetry transport and end-to-end overhead are not measured."]
    (out/"operational_tables.md").write_text("\n".join(lines)+"\n")
    compact={c:dict(wire_overhead=v["wire_overhead"],edge=v["edge"],
        arms={a:{p:{k:x[k] for k in ("raw","notifications","normal_notifications","unsupported_notifications","monitored_world_days",
            "raw_normal_per_day","normal_notifications_per_day","unsupported_notifications_per_day","by_kind")} for p,x in z.items()} for a,z in v["arms"].items()})
        for c,v in res["conditions"].items()}
    print("V21",json.dumps(compact,indent=2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("input","calibration","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.input,a.calibration,a.out)
