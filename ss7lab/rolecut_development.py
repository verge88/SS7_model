"""v0.20: native-score, role-conditioned thresholds with a global alert budget.

No changes to frozen models, KIE, traffic, or alert semantics. Role splitting
is an optimization representation only; deployment uses the original heads.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from . import detectors as D
from . import temporal_development as T
from . import normalized_development as N
from . import tail_development as V
from . import sequential_development as S
from . import episode_development as E
from . import joint_development as J
from . import evidence_development as Q
from . import spatial_development as P
from . import hybrid_development as H

CAL=P.CAL
TEST=tuple(range(50201,50209))
assert len(CAL)==16 and len(set(CAL+TEST))==24
assert not set(TEST)&set(P.TEST+Q.TEST+N.TEST+J.TEST)
HEADS=N.HEADS
ROLES=V.ROLES
SPLIT={"role_service":("sms_interception","irsf"),
       "role_all":tuple(h for h in HEADS if h!="compromise")}
CANDIDATES=("joint_frozen","role_service","role_all")
RAW_CAL=12.
NOTICE_CAL=1.5
MISSING=-1e6

def variants(p):
    raw={h:np.asarray(p["frozen:"+h],np.float64) for h in HEADS}
    return {"raw":raw,"local":{"all":np.asarray(p["local"],np.float64)}}

def expand(d,p,split):
    """Split a head into mutually exclusive channels by static node role."""
    out={}
    role=d.role.to_numpy()
    assert set(role)<=set(ROLES)
    for h,x in p.items():
        x=np.asarray(x,np.float64)
        if h in split:
            for r in ROLES:out[h+"@"+r]=np.where(role==r,x,MISSING)
        else:out[h]=x
    return out

def expand_cuts(c,split):
    return {k:float(c[h]) for h in c for k in ([h+"@"+r for r in ROLES] if h in split else [h])}

def collapse(d,p,c,split):
    """Return original-head margins. A node has one immutable role, so
    a persistent run cannot switch between role-specific subchannels."""
    role=d.role.to_numpy();out={}
    for h,x in p.items():
        x=np.asarray(x,np.float64)
        if h in split:
            cut=np.full(len(d),np.nan)
            for r in ROLES:cut[role==r]=c[h+"@"+r]
            assert np.isfinite(cut).all()
        else:cut=float(c[h])
        out[h]=x-cut
    return out,{h:0. for h in out}

def operational(d,v,model,c):
    if model.startswith("local_"):return v["local"],c
    if model in SPLIT:return collapse(d,v["raw"],c,SPLIT[model])
    return v["raw"],c

def exact_equivalence(d,p,c,split):
    exp=expand(d,p,split)
    marg,zero=collapse(d,p,c,split)
    a,b=D.budget_counts(d,exp,c);x,y=D.budget_counts(d,marg,zero)
    np.testing.assert_array_equal(a,x)
    assert [(i,h.split("@")[0]) for i,h in b]==y
    u=D.alarms(d,D.margins_for(exp,c));v=D.alarms(d,marg)
    assert [(i,h.split("@")[0]) for i,h in u]==v

def score(root,seed,frozen,models,prior,out):
    V.save_scores(root,seed,frozen,models,prior,out)

def run_cal(root,prior,prior11,prior14,prior19,out):
    saved=json.loads((prior/"selection.json").read_text())["cuts"]
    v11=json.loads((prior11/"selection.json").read_text())["cuts"]
    v14=json.loads((prior14/"selection.json").read_text())["cuts"]
    v19=json.loads((prior19/"selection.json").read_text())["cuts"]
    cuts={"normalized_frozen":saved["selected"],"v11_frozen":v11["selected"],
          "v14_frozen":v14["selected"],"v19_frozen":v19["joint_frozen"],"local_frozen":saved["local_extended"]}
    frames=[];ps=[]
    for seed in CAL:
        d,p=V.read(root,seed);frames.append(d);ps.append(variants(p))
    raw=[v["raw"] for v in ps];local=[v["local"] for v in ps]
    J.RAW_CAL,J.NOTICE_CAL=RAW_CAL,NOTICE_CAL
    logs={};results={}
    anchors=[cuts[x] for x in ("normalized_frozen","v11_frozen","v14_frozen","v19_frozen")]
    cuts["joint_frozen"],results["joint_frozen"],logs["joint_frozen"]=J.choose(frames,raw,anchors)
    print("CAL_VARIANT","joint_frozen",results["joint_frozen"],flush=True)
    # Include the exact feasible shared-threshold solution as an anchor
    # for every split arm. Coordinate search is approximate, not global.
    anchors.append(cuts["joint_frozen"])
    for n,split in SPLIT.items():
        ss=[expand(d,p,split) for d,p in zip(frames,raw)]
        aa=[expand_cuts(c,split) for c in anchors]
        old=J.MAX_GRID
        try:
            J.MAX_GRID=48
            c,r,logs[n]=J.choose(frames,ss,aa)
        finally:J.MAX_GRID=old
        # Explicit non-degradation fallback on CAL, not on TEST.
        baseline=expand_cuts(cuts["joint_frozen"],split)
        if J.quality(r)<J.quality(results["joint_frozen"]):
            c,r=baseline,dict(results["joint_frozen"])
            logs[n].append(dict(fallback="joint_frozen",cuts=c))
        cuts[n],results[n]=c,r
        collapsed=[];zero=None
        for d,p in zip(frames,raw):
            exact_equivalence(d,p,c,split)
            m,zero=collapse(d,p,c,split);collapsed.append(m)
        assert D.feasible(frames,collapsed,zero,RAW_CAL,NOTICE_CAL)
        exact=S.result(frames,collapsed,zero,n)
        for k in ("recall","macro","worst","truthful","worst_raw","worst_notice"):
            assert np.isclose(exact[k],r[k]),(n,k,exact[k],r[k])
        print("CAL_VARIANT",n,r,flush=True)
        del ss,collapsed
    cuts["local_recal"],_,logs["local_recal"]=E.choose(frames,local,"local_recal")
    for n in ("normalized_frozen","v11_frozen","v14_frozen","v19_frozen"):
        c=cuts[n];r=S.result(frames,raw,c,n)
        r["total_raw"]=sum(len(D.budget_counts(d,p,c)[0])/D.duration(d) for d,p in zip(frames,raw))
        if D.feasible(frames,raw,c,RAW_CAL,NOTICE_CAL):results[n]=r
    chosen=max(results,key=lambda n:J.quality(results[n]));cuts["selected"]=cuts[chosen]
    (out/"selection.json").write_text(json.dumps(dict(cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs,
        raw_cal=RAW_CAL,notice_cal=NOTICE_CAL,split=SPLIT),indent=2))
    pd.DataFrame([dict(model=n,**r) for n,r in results.items()]).to_csv(out/"calibration.csv",index=False)
    print("SELECTED",chosen,results[chosen],flush=True)
    return cuts,chosen

def evaluate(root,prior,prior11,prior14,prior19,out):
    cuts,selected=run_cal(root,prior,prior11,prior14,prior19,out)
    rows=[];eps=[];alerts=[];diag=[];trans=[];head_audit=[]
    for seed in TEST:
        d,p=V.read(root,seed)
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        vv=variants(p)
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for n,c in cuts.items():
            model=selected if n=="selected" else n
            pp,cc=operational(d,vv,model,c)
            if model in SPLIT:exact_equivalence(d,vv["raw"],c,SPLIT[model])
            m,e,a=T.measure(d,pp,cc,n,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a);diag.extend(E.diagnostics(d,pp,cc,e,n,seed))
            normal=d.episode.lt(0).to_numpy();raw,false=D.budget_counts(d,pp,cc)
            for h,x in pp.items():
                for role in ROLES:
                    mask=d.role.eq(role).to_numpy()
                    threshold=c[h+"@"+role] if model in SPLIT and h in SPLIT[model] else c[h]
                    head_audit.append(dict(seed=seed,model=n,head=h,role=role,raw_head=int((normal&mask&(np.asarray(x,float)>cc[h])).sum()),raw_union=len(raw),
                        false_head=sum(k==h and mask[i] for i,k in false),threshold=float(threshold),score_max=float(np.max(x[mask])) if mask.any() else np.nan))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    ha=pd.DataFrame(head_audit);ha.to_csv(out/"head_audit.csv",index=False)
    print("HEAD_AUDIT_WORST_WORLD\n",ha.loc[ha.model.eq("selected")].sort_values("raw_head",ascending=False).head(16).to_string(index=False),flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps);dg=pd.DataFrame(diag)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    why=dg[(dg.attack=="compromise")&(dg["mode"]=="truthful")].groupby(["model","reason"]).size().unstack(fill_value=0).reset_index()
    pairs=[H.paired(e,"role_service","joint_frozen"),H.paired(e,"role_all","joint_frozen"),H.paired(e,"role_all","role_service")]+[H.paired(e,"selected",b) for b in ("local_recal","v14_frozen")]
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),("compromise",comp),
                ("alerts",pd.DataFrame(alerts)),("diagnostics",dg),("truthful_misses",why),
                ("paired",pd.DataFrame(pairs)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nTRUTHFUL_MISSES\n",why.to_string(index=False),
          "\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("score","evaluate"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--seed",type=int)
    for n in ("frozen","models","prior","prior11","prior14","prior19"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="score":score(a.root,a.seed,a.frozen,a.models,a.prior,a.output)
    else:evaluate(a.root,a.prior,a.prior11,a.prior14,a.prior19,a.output)
if __name__=="__main__":main()
