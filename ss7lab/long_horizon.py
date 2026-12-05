"""V22: long-horizon held-out validation of frozen V20/V21.
Independent offline synthetic worlds; no new model fitting or threshold tuning.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from . import hybrid_incidents as V8
from . import robust_incidents as V12
from . import final_calibration as V20
from . import operational_validation as V21
from . import integrated_diagnosis as V19
from . import degradation_evidence as V9
from . import link_evidence as V13
from . import incident_diagnosis as V3
from . import fault_diagnosis as P
from . import fault_diagnosis_health as V2
from . import detectors as D

TEST24=tuple(range(110201,110225))
TEST48=tuple(range(110225,110231))
TEST=TEST24+TEST48
CONDITIONS=V20.CONDITIONS
ARMS=V20.ARMS
POLICIES=V21.POLICIES
META=V8.META
SOURCE=dict(v20_run=47504997955,v20_calibration=15926760678,
    v12_run=47393128882,v12_model=15875710525,
    v9_run=47380905403,v9_evidence=15864100892,
    v17_run=47501590803,v17_calibration=15924308967)
assert not set(TEST)&set(V20.CAL+V20.TEST+V12.TRAIN+V12.CAL+V12.TEST)
def duration(seed):
    if seed in TEST24:return 24
    if seed in TEST48:return 48
    raise ValueError(seed)
def stratum(seed):return TEST.index(seed)%6
def profile(seed):return V8.PROFILES[stratum(seed)%3]
def lifetime(seed):return "standard" if stratum(seed)<3 else "long_tail"
def world(seed,condition,out):
    assert condition in CONDITIONS
    h=duration(seed);combined=condition=="combined"
    V8.generate(seed,out,profile(seed),memory_lifecycle=True,memory_lifetime_profile=lifetime(seed),
        save_edges=True,report_freeze=combined,report_freeze_mode="partial" if combined else "full",
        report_mixed=combined,service_policy=True,service_policy_faults=combined,hours=h)

def read(root,seed,condition):
    d=pd.read_pickle(root/"data.pkl").sort_values(["seed","nid","t"]).reset_index(drop=True)
    c=json.loads((root/"columns.json").read_text())
    m=json.loads((root/"transport.json").read_text())
    a=pd.read_csv(root/"service_policy.csv");e=pd.read_csv(root/"edges.csv")
    assert len(c)==1227 and list(d.columns)==META+c
    assert d.seed.nunique()==1 and int(d.seed.iloc[0])==seed
    assert not d.duplicated(["seed","nid","t"]).any()
    assert m["seed"]==seed and m["profile"]==profile(seed) and m["hours"]==duration(seed)
    assert m["memory_model"]["lifetime_profile"]==lifetime(seed)
    n=duration(seed)*120
    assert set(d.t.unique())==set(range(D.WARM,n))
    assert d.groupby("nid").size().eq(n-D.WARM).all()
    a=d[["seed","nid","t"]].merge(a,on=["seed","nid","t"],validate="one_to_one",how="left",sort=False)
    assert len(a)==len(d) and a.observed.notna().all()
    V13.validate_edges(e)
    y=d.fault.eq("report_freeze");z=d.fault.eq("service_config_fault")
    mix=y&d.attack.eq("compromise")
    assert d.loc[d.attack.ne("normal"),"episode"].nunique()==56
    if condition=="combined":
        assert d.loc[y,"fault_episode"].nunique()==12
        assert d.loc[mix,"fault_episode"].nunique()==4 and int(mix.sum())==48
        assert d.loc[y&~mix,"attack"].eq("normal").all()
        assert d.loc[y&~mix,"fault_episode"].nunique()==8
        assert d.loc[z,"fault_episode"].nunique()==8 and d.loc[z,"attack"].eq("normal").all()
        assert m["report_cache"]["frozen_snapshots"]==int(y.sum())
    else:assert not y.any() and not z.any()
    return d,c,m,a,e

def evaluate(root,seed,condition,model,evidence_dir,previous,calibration,out):
    d,cols,m,a,e=read(root,seed,condition)
    cr=calibration/"calibration.json";cal=json.loads(cr.read_text())
    t=time.perf_counter()
    b,ev,r,hashes,original=V20.load_frozen(model,evidence_dir,previous)
    assert hashes==cal["hashes"] and cols==b["features"]
    assert cal["cal"]==list(V20.CAL) and cal["test"]==list(V20.TEST)
    assert cal["parameters"]["original"]==original and cal["primary"]==V20.PRIMARY and cal["total"]==V20.TOTAL
    scores=V12.scores(d,b);es=V9.score(d,ev,"pooled")
    inference=time.perf_counter()-t
    t=time.perf_counter()
    report,policy=V20.evidence(d,a,r);fixed=report|(policy==2)
    edges=V13.observe(e.assign(extra_missing=False))
    scheduled,physical=V13.episodes(edges,d)
    rule_time=time.perf_counter()-t
    edge=V13.edge_metrics(edges)
    edge["scheduled_episodes"]=dict(total=len(scheduled),detected=sum(x["confirmed_detected"] for x in scheduled))
    edge["physical_episodes"]=dict(total=len(physical),detected=sum(x["detected"] for x in physical))
    pred=d[META].copy();pred["report_warning"]=report;pred["policy_warning"]=policy==2
    pred["policy_state"]=policy
    res=dict(source=SOURCE,seed=seed,condition=condition,hours=duration(seed),profile=profile(seed),lifetime=lifetime(seed),
        hashes=hashes,calibration_hash=V9.sha(cr),world_hashes={k:V9.sha(root/k) for k in ("data.pkl","columns.json","transport.json","edges.csv","service_policy.csv")},
        background_digest=m["background_digest"],fault_episodes=m["fault_episodes"],
        rows=len(d),timing=dict(inference_seconds=inference,rule_and_edge_seconds=rule_time),
        wire=dict(kie_bytes=m["kie_wire_bytes"],probe_bytes=m["probe_wire_bytes"],max_kie_util=m["max_kie_util"],
            probe_max_util=m["probe_max_util"],max_total_util_including_probes=m["max_total_util_including_probes"]),
        edge=edge,arms={})
    out.mkdir(parents=True,exist_ok=True)
    for name in ARMS:
        par=cal["parameters"][name]
        q,z,ex=V20.decide(scores,par["cuts"],es,par["evidence_cut"],fixed)
        pred[name+"_decision"]=z
        pred[name+"_attack"]=np.logical_or.reduce([q[k] for k in V3.ATTACKS])
        pred[name+"_fault"]=np.logical_or.reduce([q[k] for k in V8.CAUSES])
        pred[name+"_compromise"]=q["compromise"];pred[name+"_withheld"]=False
        pred[name+"_physical"]=ex
        for h in V8.HEADS:pred[name+"_"+h]=q[h]
        mm=V20.metrics(d,q,z,ex)
        item=dict(metrics=mm,operational={},daily=[])
        for pol in POLICIES:
            op,events,ep=V21.summarize(pred,name,pol)
            assert op["raw"]==mm["any_alert"]
            item["operational"][pol]=op
            events.to_csv(out/f"{name}_{pol}_notifications.csv",index=False)
            ep.to_csv(out/f"{name}_{pol}_episodes.csv",index=False)
            # Fixed 24-hour day bins within each continuous realization.
            # Do not reset notification state at midnight.
            for day,g in pred.groupby(pred.t//2880):
                ix=g.index.to_numpy();en=events[events.t//2880==day]
                cc=P.confusion(V2.any_label(d.iloc[ix]),z[ix]!=0)
                observed=g.t.nunique()/2880
                item["daily"].append(dict(day=int(day),policy=pol,observed_days=observed,
                    **cc,notifications=len(en),normal_notifications=int(en.normal_at_dispatch.sum()),
                    unsupported_notifications=int(en.unsupported_3_windows.sum())))
        res["arms"][name]=item
    pred.to_csv(out/"predictions.csv.gz",index=False,compression="gzip")
    pd.DataFrame(scheduled).to_csv(out/"edge_scheduled.csv",index=False)
    pd.DataFrame(physical).to_csv(out/"edge_physical.csv",index=False)
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    (out/"transport.json").write_text(json.dumps(m,indent=2))
    (out/"columns.json").write_text(json.dumps(cols))
    print("WORLD_RESULT",seed,condition,json.dumps({k:v["metrics"]["any_alert"] for k,v in res["arms"].items()}),flush=True)

def add_conf(xs):return {k:sum(int(x[k]) for x in xs) for k in ("tp","fn","fp","tn")}
def rates(x):
    return dict(recall=x["tp"]/max(1,x["tp"]+x["fn"]),fpr=x["fp"]/max(1,x["fp"]+x["tn"]))
def pool(rows,name):
    ms=[x["arms"][name]["metrics"] for x in rows]
    raw=add_conf([m["any_alert"] for m in ms])
    heads={h:dict(test=add_conf([m["heads"][h]["test"] for m in ms]),
        episodes=sum(m["heads"][h]["episodes"] for m in ms),
        detected=sum(m["heads"][h]["detected"] for m in ms)) for h in V8.HEADS[:-1]}
    ep=dict(total=sum(m["attack_episodes"]["episodes"] for m in ms),detected=sum(m["attack_episodes"]["detected"] for m in ms))
    exposure={h:dict(total=sum(m["exposure_episodes"][h]["total"] for m in ms),detected=sum(m["exposure_episodes"][h]["detected"] for m in ms))
        for h in ("compromise","processor_fault")}
    out=dict(raw=raw,**rates(raw),heads=heads,attack_class_episodes=ep,exposure_episodes=exposure,
        joint=np.sum([m["joint"] for m in ms],axis=0).tolist(),
        fault_only_as_attack=sum(m["fault_only_as_attack"] for m in ms),
        attack_only_as_fault=sum(m["attack_only_as_fault"] for m in ms),
        unknown=sum(m["unknown"] for m in ms),
        world_fpr_over_1pct=sum(rates(m["any_alert"])["fpr"]>.01 for m in ms),
        worst_world_fpr=max(rates(m["any_alert"])["fpr"] for m in ms),
        constraints_violations={k:v for m in ms for k,v in m["constraints"].items() if v["false_alerts"]>v["limit"]},
        operational={})
    for policy in POLICIES:
        ops=[x["arms"][name]["operational"][policy] for x in rows]
        days=sum(o["monitored_world_days"] for o in ops)
        kinds={}
        for h in sorted(set().union(*(o["by_kind"] for o in ops))):
            zs=[o["by_kind"][h] for o in ops if h in o["by_kind"]]
            kinds[h]={k:sum(z[k] for z in zs) for k in ("total","eligible","notified","typed_notified")}
        normals=sum(o["normal_notifications"] for o in ops)
        unsupported=sum(o["unsupported_notifications"] for o in ops)
        daily=[z for x in rows for z in x["arms"][name]["daily"] if z["policy"]==policy]
        out["operational"][policy]=dict(days=days,notifications=sum(o["notifications"] for o in ops),
            normal_notifications=normals,unsupported_notifications=unsupported,
            raw_normal_per_day=raw["fp"]/days,normal_notifications_per_day=normals/days,
            unsupported_notifications_per_day=unsupported/days,
            worlds_over_raw20=sum(o["raw_normal_per_day"]>20 for o in ops),
            worlds_over_notice2=sum(o["unsupported_notifications_per_day"]>2 for o in ops),
            day_bins_over_raw20=sum(z["fp"]>20*z["observed_days"] for z in daily),
            day_bins_over_notice2=sum(z["unsupported_notifications"]>2*z["observed_days"] for z in daily),
            day_bins=len(daily),by_kind=kinds)
    return out

def bootstrap(rows):
    # Independent seeds, stratified by workload/lifetime. In the 48h
    # subset n=1 per stratum, no meaningful within-stratum uncertainty.
    if len(rows)<12:return None
    ids=[[i for i,x in enumerate(rows) if stratum(x["seed"])==s] for s in range(6)]
    assert all(len(q)>=2 for q in ids)
    rng=np.random.default_rng(110301)
    ix=np.concatenate([rng.choice(q,size=(10000,len(q)),replace=True) for q in ids],axis=1)
    result={}
    for metric in ("recall","fpr","attack_class_recall","unsupported_per_day"):
        vals=[]
        for name in ARMS:
            a=[]
            for x in rows:
                m=x["arms"][name]["metrics"];c=m["any_alert"]
                if metric=="recall":a.append([c["tp"],c["tp"]+c["fn"]])
                elif metric=="fpr":a.append([c["fp"],c["fp"]+c["tn"]])
                elif metric=="attack_class_recall":a.append([m["attack_episodes"]["detected"],m["attack_episodes"]["episodes"]])
                else:
                    o=x["arms"][name]["operational"]["same_channel"]
                    a.append([o["unsupported_notifications"],o["monitored_world_days"]])
            a=np.asarray(a,float);t=a[ix].sum(axis=1)
            vals.append((a[:,0].sum()/a[:,1].sum(),t[:,0]/t[:,1]))
        delta=vals[1][1]-vals[0][1]
        result[metric]=dict(original=float(vals[0][0]),joint=float(vals[1][0]),delta=float(vals[1][0]-vals[0][0]),
            joint_ci95=np.quantile(vals[1][1],[.025,.975]).tolist(),paired_delta_ci95=np.quantile(delta,[.025,.975]).tolist())
    return result

def pair_check(a,b,pa,pb):
    for k in ("seed","hours","profile","lifetime","hashes","calibration_hash","background_digest"):
        assert a[k]==b[k],(a["seed"],k)
    assert a["fault_episodes"]==[x for x in b["fault_episodes"] if x["kind"] not in ("report_freeze","service_config_fault")]
    x=pd.read_csv(pa,usecols=META);y=pd.read_csv(pb,usecols=META)
    common=[k for k in META if k not in ("fault","fault_episode")]
    pd.testing.assert_frame_equal(x[common],y[common],check_exact=True)
    novel=y.fault.isin(["report_freeze","service_config_fault"])
    assert x.loc[novel,"fault"].eq("none").all()
    pd.testing.assert_frame_equal(x.loc[~novel,META],y.loc[~novel,META],check_exact=True)

def aggregate(root,out):
    worlds={};paths={}
    for seed in TEST:
        for c in CONDITIONS:
            p=root/f"v22-world-{seed}-{c}";x=json.loads((p/"summary.json").read_text())
            assert (x["seed"],x["condition"],x["hours"])==(seed,c,duration(seed))
            assert x["source"]==SOURCE
            worlds[seed,c]=x;paths[seed,c]=p
        pair_check(worlds[seed,"control"],worlds[seed,"combined"],paths[seed,"control"]/"predictions.csv.gz",paths[seed,"combined"]/"predictions.csv.gz")
    assert len({x["calibration_hash"] for x in worlds.values()})==1
    assert all(x["hashes"]==worlds[TEST[0],"control"]["hashes"] for x in worlds.values())
    result=dict(source=SOURCE,test24=list(TEST24),test48=list(TEST48),
        total_worlds=len(worlds),total_hours=sum(x["hours"] for x in worlds.values()),groups={})
    tab=[];kindtab=[];daytab=[]
    for h,seeds in ((24,TEST24),(48,TEST48)):
        for c in CONDITIONS:
            rows=[worlds[s,c] for s in seeds]
            edge=dict(confirmed=add_conf([x["edge"]["confirmed"] for x in rows]),
                scheduled_episodes={k:sum(x["edge"]["scheduled_episodes"][k] for x in rows) for k in ("total","detected")},
                physical_episodes={k:sum(x["edge"]["physical_episodes"][k] for x in rows) for k in ("total","detected")})
            hours=sum(x["hours"] for x in rows)
            wire={k:sum(x["wire"][k] for x in rows) for k in ("kie_bytes","probe_bytes")}
            group=dict(seeds=list(seeds),hours=hours,rows=sum(x["rows"] for x in rows),edge=edge,wire=wire,
                bootstrap=bootstrap(rows),arms={})
            for name in ARMS:
                z=pool(rows,name);group["arms"][name]=z
                op=z["operational"]["same_channel"]
                tab.append(dict(hours_per_world=h,condition=c,arm=name,worlds=len(rows),hours=hours,
                    **z["raw"],recall=z["recall"],fpr=z["fpr"],worlds_fpr_over_1pct=z["world_fpr_over_1pct"],
                    worst_world_fpr=z["worst_world_fpr"],attack_detected=z["attack_class_episodes"]["detected"],
                    attack_total=z["attack_class_episodes"]["total"],raw_normal_per_day=op["raw_normal_per_day"],
                    unsupported_per_day=op["unsupported_notifications_per_day"],normal_notice_per_day=op["normal_notifications_per_day"],
                    worlds_over_raw20=op["worlds_over_raw20"],worlds_over_notice2=op["worlds_over_notice2"]))
                for kind,k in op["by_kind"].items():kindtab.append(dict(hours=h,condition=c,arm=name,kind=kind,**k))
                for x in rows:
                    for day in x["arms"][name]["daily"]:
                        daytab.append(dict(seed=x["seed"],hours=h,condition=c,arm=name,profile=x["profile"],lifetime=x["lifetime"],**day))
            result["groups"][f"{h}h_{c}"]=group
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    pd.DataFrame(tab).to_csv(out/"main_table.csv",index=False)
    pd.DataFrame(kindtab).to_csv(out/"episode_table.csv",index=False)
    pd.DataFrame(daytab).to_csv(out/"daily_table.csv",index=False)
    (out/"world_summaries.json").write_text(json.dumps(list(worlds.values()),indent=2))
    lines=["# V22 frozen long-horizon evaluation","",
        "| Duration | Condition | Cuts | Worlds | Model hours | Recall % | FPR % | Worlds FPR >1% | Attack class episodes | Unsupported/day |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for x in tab:
        lines.append(f"| {x['hours_per_world']}h | {x['condition']} | {x['arm']} | {x['worlds']} | {x['hours']} | {100*x['recall']:.3f} | {100*x['fpr']:.4f} | {x['worlds_fpr_over_1pct']} | {x['attack_detected']}/{x['attack_total']} | {x['unsupported_per_day']:.3f} |")
    lines+=["","Frozen V20 thresholds; V21 same-channel (includes aggregate generic channel) notification policy.",
        "24h and 48h groups kept separate: fixed incident count per realization gives lower incident density at 48h.",
        "No threshold selection on these data. Bootstrap only for 24h groups. Simulated wire bytes exclude external instrumentation."]
    (out/"tables.md").write_text("\n".join(lines)+"\n")
    print("V22",json.dumps(dict(total_hours=result["total_hours"],worlds=result["total_worlds"],table=tab,
        edge={k:v["edge"] for k,v in result["groups"].items()},bootstrap={k:v["bootstrap"] for k,v in result["groups"].items()}),indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("world","evaluate","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=CONDITIONS)
    for k in ("input","model","evidence","previous","calibration"):p.add_argument("--"+k,type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="world":world(a.seed,a.condition,a.out)
    elif a.mode=="evaluate":evaluate(a.input,a.seed,a.condition,a.model,a.evidence,a.previous,a.calibration,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
