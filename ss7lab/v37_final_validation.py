"""Frozen V37 dissertation detector: independent large-scale validation.

No labels enter inference; role ablation starts upstream of all temporal
features. New reporting faults are injected in the abstract simulator only.
"""
import argparse,json,time
from pathlib import Path
from collections import Counter,deque
from unittest.mock import patch
import numpy as np
import pandas as pd
import joblib
from . import v37_tail as V
from . import v37_diagnosis as D
from . import v37_diagnosis_study as S
from . import v37_operating_point as O
from . import v37_predict as P
from . import report_fault as RF

CAL=tuple(range(128101,128107))
TEST=tuple(range(128201,128267))
NOVEL={"report_lag":tuple(range(128267,128279)),
       "report_counter_dropout":tuple(range(128279,128291))}
NEW=CAL+TEST+tuple(s for ss in NOVEL.values() for s in ss)
assert len(set(NEW))==96 and not set(NEW)&set(V.CAL+V.TEST+V.CERT+V.DEV)
# Reuse the exact V37 generator, manifest validation and preparation.
# Index modulo six fixes balanced load and lifetime strata.
def activate_worlds():
    V.TEST=NEW

ARMS=("full","no_role_fixed","no_role_recal")
TARGET=O.TARGET_FPR

def kind_for(seed):
    return next((h for h,ss in NOVEL.items() if seed in ss),"known")

def delayed_publish(mode):
    def publish(self,observed,frozen,partial=False):
        if not hasattr(self,"validation_history"):
            self.validation_history={}
        out={}
        for node,value in observed.items():
            current=Counter(value)
            hist=self.validation_history.setdefault(node,deque(maxlen=2))
            if node in frozen:
                assert len(hist)==2
                if mode=="report_lag":
                    # A moving two-window acquisition delay; unlike a
                    # frozen snapshot, successive old snapshots advance.
                    c=hist[0].copy()
                elif mode=="report_counter_dropout":
                    # Acquisition loses the complete processor-counter
                    # block; other current measurements remain intact.
                    c=Counter({k:v for k,v in current.items() if k[0]!="proc"})
                else:raise ValueError(mode)
                self.frozen+=1
                self.changed+=int(c!=current)
            else:c=current.copy()
            hist.append(current.copy())
            out[node]=c
        self.last={n:c.copy() for n,c in out.items()}
        return out
    return publish

def generate(seed,condition,path):
    mode=kind_for(seed)
    if mode=="known":V.world(seed,condition,path)
    else:
        assert condition=="combined"
        # Schedule and transport unchanged. Existing report_fault slots
        # are used exclusively for new mechanisms. Original schedule
        # label is retained solely for old generator validation.
        with patch.object(RF.ReportCache,"publish",delayed_publish(mode)):
            V.world(seed,condition,path)

def prepare(seed,condition,raw,full,off,models,evidence,previous,calibration):
    V.prepare(raw,seed,condition,models,evidence,previous,calibration,full)
    if seed in CAL or seed in TEST:
        # score_roles is evaluated before max(main, role), V20 heads,
        # temporal statistics, cascade and diagnosis. Exact intervention,
        # no removal of role identifiers or changing transport.
        with patch.object(V.V8,"score_roles",lambda d,models:np.zeros(len(d),float)):
            V.prepare(raw,seed,condition,models,evidence,previous,calibration,off)

def infer(d,m,frozen,artifact,cut):
    assert frozen.columns==m["columns"] and frozen.source==(m["hashes"],m["calibration_hash"])
    bundle=artifact["diagnosis"]
    assert frozen.hashes==bundle["hashes"] and frozen.params==bundle["gate_params"]
    required=list(dict.fromkeys([*D.KEYS,*frozen.columns,"policy_warning","report_warning",*("baseline_"+h for h in D.ATTACKS)]))
    assert not set(required)&{"attack","fault","episode","fault_episode","severity"}
    obs=d.loc[:,required].copy().reset_index(drop=True)
    x=obs[frozen.columns].to_numpy(np.float32)
    g,_=V.cascade_alarm(obs,x,frozen.models[37],{},{},frozen.models[34],{},{"180":frozen.models[31]},frozen.params)
    provisional=D.decide(obs,g,D.evidence(obs,bundle["model"]),bundle["cuts"])
    gate=O.accepted(obs,provisional,artifact["policy"])
    score=O.support_score(obs,provisional,artifact["ranker"])
    # Match the production predictor with its original cut. No hidden
    # state, ground truth, future timestamps or recalibration on TEST.
    original=O.apply(obs,provisional,artifact["policy"],artifact["ranker"],artifact["cut"])
    assert np.array_equal(original.alarm,gate&(score>artifact["cut"]))
    selected=original if cut==artifact["cut"] else O.apply(obs,provisional,artifact["policy"],artifact["ranker"],cut)
    return selected,gate,score,original

def episode(d,truth,h,key,notices):
    return S.episode_counts(d,truth,h,key,notices)

def metrics(d,p):
    z=O.measures(d,p.alarm,p.notice)
    y=d.attack.ne("normal");f=d.fault.ne("none")
    ta=p.loc[:,D.ATTACKS].any(axis=1);tf=p.loc[:,D.FAULTS].any(axis=1)
    z.update(attack_windows=int(y.sum()),attack_tp=int((y&p.alarm).sum()),
        typed_attack_tp=int((y&ta).sum()),typed_fault_tp=int((f&tf).sum()),
        fault_only=int((f&~y).sum()),fault_only_as_attack=int((f&~y&ta).sum()),
        attack_only=int((y&~f).sum()),attack_only_as_fault=int((y&~f&tf).sum()),
        mixed=int((y&f).sum()),mixed_both=int((y&f&ta&tf).sum()),
        undetermined=int(p.state.eq("undetermined").sum()),notices=int(p.notice.sum()))
    rows=[]
    for h in (*D.ATTACKS,*D.FAULTS,*NOVEL):
        attack=h in D.ATTACKS;truth=d.attack.eq(h) if attack else d.fault.eq(h)
        key="episode" if attack else "fault_episode"
        generic=episode(d,truth,h,key,p.notice)
        if h in NOVEL:
            typed=episode(d,truth,h,key,p.notice&V.V21.confirm(d,p.state.eq("undetermined")))
            known=episode(d,truth,h,key,p.notice&V.V21.confirm(d,tf))
            rows.append(dict(cause=h,generic=generic["detected"],typed=0,total=generic["total"],
                unknown=typed["detected"],known_fault_label=known["detected"],
                windows=int(truth.sum()),hit=int((truth&p.alarm).sum()),correct=0))
        else:
            typed=episode(d,truth,h,key,p.notice&V.V21.confirm(d,p[h]))
            rows.append(dict(cause=h,generic=generic["detected"],typed=typed["detected"],total=generic["total"],
                unknown=0,known_fault_label=0,windows=int(truth.sum()),
                hit=int((truth&p.alarm).sum()),correct=int((truth&p[h]).sum())))
    roles=[]
    for role in V.V8.ROLES:
        m=d.role.eq(role)
        q=d.attack.eq("compromise")&m
        a=episode(d,q,"compromise","episode",p.notice)
        b=episode(d,q,"compromise","episode",p.notice&V.V21.confirm(d,p.compromise))
        normal=m&~y&~f
        roles.append(dict(role=role,generic=a["detected"],typed=b["detected"],total=a["total"],
            normal=int(normal.sum()),fp=int((normal&p.alarm).sum()),
            windows=int(q.sum()),hit=int((q&p.alarm).sum()),correct=int((q&p.compromise).sum())))
    return dict(counts=z,by_cause=rows,by_role=roles)

def check_pair(d,a,m,n):
    pd.testing.assert_frame_equal(d[list(V.META)],a[list(V.META)])
    assert m["world_hashes"]==n["world_hashes"] and m["background_digest"]==n["background_digest"]
    assert m["wire"]==n["wire"] and m["columns"]==n["columns"]
    # Only compromise's score stream and its temporal derivatives may
    # differ in the 240-feature vector. Other raw heads are unchanged.
    cols=[c for c in m["columns"] if not (c=="score_compromise" or c.startswith("score_compromise_"))]
    pd.testing.assert_frame_equal(d[cols],a[cols])
    assert np.all(d.score_compromise.to_numpy()+1e-12>=a.score_compromise.to_numpy())

def world(seed,condition,raw,full,off,package,calibration,out):
    d,m=V.load(full,seed,condition)
    frozen=S.FrozenTrial(package/"models")
    artifact=joblib.load(package/"incident-detector.joblib")
    locked=json.loads((package/"operating_point.json").read_text())
    assert artifact["cut"]==locked["cut"] and tuple(artifact["policy"])==tuple(locked["policy"])
    assert float(locked["target"])==TARGET
    p,g,s,_=infer(d,m,frozen,artifact,artifact["cut"])
    # Directly verify inference API with strictly observation-only frame.
    required=list(dict.fromkeys([*D.KEYS,*frozen.columns,"policy_warning","report_warning",*("baseline_"+h for h in D.ATTACKS)]))
    check=P.predict(d[required],frozen,artifact)
    pd.testing.assert_frame_equal(p.reset_index(drop=True),check.drop(columns=D.KEYS).reset_index(drop=True))
    mode=kind_for(seed)
    offd=offm=None
    if mode=="known":
        offd,offm=V.load(off,seed,condition);check_pair(d,offd,m,offm)
    model_hash=V.V9.sha(package/"incident-detector.joblib")
    out.mkdir(parents=True,exist_ok=True)
    if seed in CAL:
        assert offd is not None
        _,og,os,_=infer(offd,offm,frozen,artifact,artifact["cut"])
        normal=d.attack.eq("normal")&d.fault.eq("none")
        z=dict(seed=seed,condition=condition,model_hash=model_hash,normal=int(normal.sum()),
            full_fp=int((normal&p.alarm).sum()),off_negatives=os[normal&og].tolist())
        (out/"cal.json").write_text(json.dumps(z))
        return
    cutinfo=json.loads((calibration/"cut.json").read_text())
    assert cutinfo["model_hash"]==model_hash and cutinfo["cal"]==list(CAL)
    if mode!="known":
        # Rename only evaluation truth, after all features and predictions
        # are produced. No retraining or threshold selection on novel data.
        d=d.copy();d.loc[d.fault.eq("report_freeze"),"fault"]=mode
        assert d.fault.eq(mode).any()
    z=dict(seed=seed,condition=condition,kind=mode,hours=m["hours"],model_hash=model_hash,
        cut_hash=V.V9.sha(calibration/"cut.json"),wire=m["wire"],arms={"full":metrics(d,p)})
    e,truth=V.V28.read_edges(full,m);edge=V.edge_hold(e,3)
    z["edge"]=V.P.confusion(truth.failed.eq(1).to_numpy(),edge)
    assert z["edge"]==m["edge"]["retention_options"]["3"]
    if offd is not None:
        q,_,_,fixed=infer(offd,offm,frozen,artifact,cutinfo["off_cut"])
        z["arms"].update(no_role_fixed=metrics(d,fixed),no_role_recal=metrics(d,q))
    (out/"result.json").write_text(json.dumps(z,indent=2))
    print("V37_FINAL_WORLD",seed,condition,mode,json.dumps({h:a["counts"] for h,a in z["arms"].items()}),flush=True)

def calibrate(root,out):
    rows=[json.loads(p.read_text()) for p in root.glob("*/cal.json")]
    assert len(rows)==12 and {(r["seed"],r["condition"]) for r in rows}=={(s,c) for s in CAL for c in V.CONDITIONS}
    assert len({r["model_hash"] for r in rows})==1
    grouped={c:(sum(r["normal"] for r in rows if r["condition"]==c),[v for r in rows if r["condition"]==c for v in r["off_negatives"]]) for c in V.CONDITIONS}
    cut=O.score_cut(grouped)
    counts={c:dict(normal=n,fp=sum(v>cut for v in vs),full_fp=sum(r["full_fp"] for r in rows if r["condition"]==c)) for c,(n,vs) in grouped.items()}
    assert all(v["fp"]<=int(.8*TARGET*v["normal"]) for v in counts.values())
    out.mkdir(parents=True,exist_ok=True)
    z=dict(model_hash=rows[0]["model_hash"],cal=list(CAL),off_cut=cut,target=TARGET,counts=counts)
    (out/"cut.json").write_text(json.dumps(z,indent=2))
    print("V37_ROLE_CAL",json.dumps(z),flush=True)

METRICS={"recall":("tp","positive"),"precision":("tp","pred_positive"),"fpr":("fp","normal"),
    "attack_window_recall":("attack_tp","attack_windows"),"technical_window_recall":("fault_tp","fault_windows"),
    "attack_episode_recall":("attack_hit","attack_total"),"compromise_episode_recall":("compromise_hit","compromise_total"),
    "fault_episode_recall":("fault_hit","fault_total"),"typed_attack_window_recall":("typed_attack_tp","attack_windows"),
    "typed_fault_window_recall":("typed_fault_tp","fault_windows"),
    "fault_only_as_attack_rate":("fault_only_as_attack","fault_only"),"attack_only_as_fault_rate":("attack_only_as_fault","attack_only")}
def enriched(q):
    return {**q,"positive":q["tp"]+q["fn"],"pred_positive":q["tp"]+q["fp"]}

def ratios(q):
    q=enriched(q)
    return {**{k:q[a]/q[b] if q[b] else None for k,(a,b) in METRICS.items()},
        "f1":2*q["tp"]/(2*q["tp"]+q["fp"]+q["fn"])}

def total(rows):
    return {k:sum(r[k] for r in rows) for k in rows[0]}

def aggregate(root,out):
    rr=[json.loads(p.read_text()) for p in root.glob("*/result.json")]
    expected={(s,c) for s in TEST for c in V.CONDITIONS}|{(s,"combined") for ss in NOVEL.values() for s in ss}
    assert len(rr)==156 and {(r["seed"],r["condition"]) for r in rr}==expected
    assert len({(r["model_hash"],r["cut_hash"]) for r in rr})==1
    assert all(r["hours"]==24 and r["kind"]==kind_for(r["seed"]) for r in rr)
    summary=[];by_cause=[];by_role=[];worlds=[];deltas=[];edges=[]
    for name in ("control","combined",*NOVEL):
        known=name in V.CONDITIONS
        rows=sorted([r for r in rr if r["kind"]=="known" and r["condition"]==name] if known else [r for r in rr if r["kind"]==name],key=lambda r:r["seed"])
        assert len(rows)==(66 if known else 12)
        e=total([r["edge"] for r in rows]);edges.append(dict(group=name,**e,recall=e["tp"]/(e["tp"]+e["fn"]),fpr=e["fp"]/(e["fp"]+e["tn"])))
        rng=np.random.default_rng(128401)
        ix=np.concatenate([rng.choice([i for i,r in enumerate(rows) if V.index(r["seed"])%6==j],size=(10000,len(rows)//6),replace=True) for j in range(6)],axis=1)
        for arm in ARMS if known else ("full",):
            qs=[r["arms"][arm]["counts"] for r in rows];pool=total(qs);a=ratios(pool)
            each=[ratios(q) for q in qs]
            z=dict(group=name,arm=arm,worlds=len(rows),hours=24*len(rows),**pool,**a)
            for k in a:
                vals=np.array([v[k] for v in each if v[k] is not None],float)
                if len(vals):
                    z[k+"_mean"]=float(vals.mean());z[k+"_sd"]=float(vals.std(ddof=1))
            z["worst_fpr"]=max(v["fpr"] for v in each)
            z["worlds_above_target"]=sum(v["fpr"]>TARGET for v in each)
            fp=np.array([q["fp"] for q in qs]);nn=np.array([q["normal"] for q in qs])
            z["fpr_upper975"]=float(np.quantile(fp[ix].sum(axis=1)/nn[ix].sum(axis=1),.975))
            summary.append(z)
            for r,q,v in zip(rows,qs,each):
                worlds.append(dict(group=name,arm=arm,seed=r["seed"],**q,**v))
            for field,key,dest in (("by_cause","cause",by_cause),("by_role","role",by_role)):
                for h in [q[key] for q in rows[0]["arms"][arm][field]]:
                    v=[{k:n for k,n in q.items() if k!=key} for r in rows for q in r["arms"][arm][field] if q[key]==h]
                    t=total(v);dest.append(dict(group=name,arm=arm,**{key:h},**t))
            if known and arm!="full":
                ref=[enriched(r["arms"]["full"]["counts"]) for r in rows]
                cur=[enriched(q) for q in qs]
                for k,(num,den) in METRICS.items():
                    x=np.array([q[num] for q in ref]);n=np.array([q[den] for q in ref])
                    y=np.array([q[num] for q in cur]);m=np.array([q[den] for q in cur])
                    if not n.sum() or not m.sum():continue
                    with np.errstate(divide="ignore",invalid="ignore"):
                        b=x[ix].sum(axis=1)/n[ix].sum(axis=1)-y[ix].sum(axis=1)/m[ix].sum(axis=1)
                    b=b[np.isfinite(b)]
                    deltas.append(dict(group=name,arm=arm,metric=k,full_minus_off_pp=100*(x.sum()/n.sum()-y.sum()/m.sum()),
                        ci95=(100*np.quantile(b,[.025,.975])).tolist()))
                # Class-correct compromise episodes, paired by world.
                for role in ("all",*V.V8.ROLES):
                    def rc(r,a):
                        v=[q for q in r["arms"][a]["by_role"] if role=="all" or q["role"]==role]
                        return sum(q["typed"] for q in v),sum(q["total"] for q in v)
                    x,n=np.array([rc(r,"full") for r in rows]).T;y,m=np.array([rc(r,arm) for r in rows]).T
                    np.testing.assert_array_equal(n,m)
                    b=(x[ix].sum(axis=1)-y[ix].sum(axis=1))/n[ix].sum(axis=1)
                    deltas.append(dict(group=name,arm=arm,metric="correct_compromise_episode_"+role,
                        full_minus_off_pp=100*(x.sum()-y.sum())/n.sum(),ci95=(100*np.quantile(b,[.025,.975])).tolist()))
    out.mkdir(parents=True,exist_ok=True)
    for name,v in (("summary",summary),("by_cause",by_cause),("by_role",by_role),("worlds",worlds),("paired_deltas",deltas),("physical_edges",edges)):
        pd.DataFrame(v).to_csv(out/(name+".csv"),index=False)
    (out/"evaluation.json").write_text(json.dumps(dict(summary=summary,by_cause=by_cause,by_role=by_role,deltas=deltas,edges=edges,worlds=rr),indent=2))
    print("V37_FINAL_RESULTS",json.dumps(summary),flush=True)
    print("V37_FINAL_CAUSES",json.dumps(by_cause),flush=True)
    print("V37_FINAL_ROLE",json.dumps(by_role),flush=True)
    print("V37_FINAL_DELTAS",json.dumps(deltas),flush=True)
    print("V37_FINAL_EDGES",json.dumps(edges),flush=True)

def main():
    activate_worlds()
    p=argparse.ArgumentParser()
    p.add_argument("--mode",required=True,choices=("generate","prepare","evaluate","calibrate","aggregate"))
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=V.CONDITIONS)
    for k in ("raw","full","off","models","evidence","previous","calibration","package","input","out"):
        p.add_argument("--"+k,type=Path)
    a=p.parse_args()
    if a.mode=="generate":generate(a.seed,a.condition,a.out)
    elif a.mode=="prepare":prepare(a.seed,a.condition,a.raw,a.full,a.off,a.models,a.evidence,a.previous,a.calibration)
    elif a.mode=="evaluate":world(a.seed,a.condition,a.raw,a.full,a.off,a.package,a.calibration,a.out)
    elif a.mode=="calibrate":calibrate(a.input,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
