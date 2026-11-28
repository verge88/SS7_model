"""v0.25: role-tail and leave-one-out peer calibration for v0.24 specialists.

The experiment reuses frozen v0.24 CAL/TEST score artifacts. No simulator,
attack, KIE payload, model features, persistence, cooldown, or alert budgets are
changed. The only new signal is a monotone role-tail transform of the SP/STP
specialist behavior score and an optional same-epoch leave-self-out peer excess
computed at the hierarchical coordinator.

Reference maps and operational thresholds are fitted on CAL only. TEST labels
are used exclusively for final evaluation and diagnostic frontiers.
"""
import argparse,json,warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from . import detectors as D
from . import temporal_development as T
from . import normalized_development as N
from . import tail_development as V
from . import sequential_development as S
from . import episode_development as E
from . import joint_development as J
from . import rolecut_development as R
from . import focus_development as F
from . import hybrid_development as H

CAL=F.CAL
TEST=F.TEST
assert len(set(CAL+TEST))==16
HEADS=N.HEADS
ROLES=V.ROLES
FOCUS=F.FOCUS
BEHAVIOR=F.BEHAVIOR
SPLIT=(BEHAVIOR,)
RAW_CAL=F.RAW_CAL
NOTICE_CAL=F.NOTICE_CAL
MISSING=R.MISSING
CANDIDATES=("tail","tail_peer25","tail_peer50","tail_fused25","tail_fused_peer")

def _sources(p):
    v=F.variants(p)
    return v["specialist"],v["joint_frozen"]

def reference(root):
    """CAL-only benign empirical role maps for specialist and frozen scores.

    Freshness for the focused roles is recovered from the v0.24 specialist
    convention: a missing/stale KIE report is forced exactly to zero.
    """
    chunks={k:{r:[] for r in FOCUS} for k in ("specialist","frozen")}
    for seed in CAL:
        d,p=V.read(root,seed);spec,raw=_sources(p)
        sx=np.asarray(spec[BEHAVIOR],float);fx=np.asarray(raw[BEHAVIOR],float)
        neg=d.episode.lt(0).to_numpy();fresh=sx>0.
        for role in FOCUS:
            m=neg&fresh&d.role.eq(role).to_numpy()
            assert m.sum()>=100,(seed,role,int(m.sum()))
            chunks["specialist"][role].append(sx[m])
            chunks["frozen"][role].append(fx[m])
    maps={k:{r:V.tail_map(np.concatenate(chunks[k][r])) for r in FOCUS} for k in chunks}
    return maps

def role_tail(d,x,maps,fresh):
    out=np.full(len(d),MISSING,float);role=d.role.to_numpy()
    x=np.asarray(x,float);fresh=np.asarray(fresh,bool)
    for r in FOCUS:
        m=(role==r)&fresh
        if m.any():out[m]=V.transform(x[m],maps[r])
    return out

def peer_excess(d,x):
    """Same-epoch leave-self-out role-relative excess in logit score space.

    No labels, future windows, topology audit fields, or local hidden features
    are used. At least two fresh peers are required; otherwise the contribution
    is zero and the absolute tail score remains available.
    """
    x=np.asarray(x,float);out=np.zeros(len(d),float);roles=d.role.to_numpy()
    for role in FOCUS:
        ix=np.flatnonzero(roles==role)
        if not len(ix):continue
        cur=x[ix];fresh=cur>0.
        logit=np.full(len(ix),np.nan,float)
        q=np.clip(cur[fresh],1e-8,1-1e-8)
        logit[fresh]=np.log(q/(1-q))
        frame=pd.DataFrame({"row":ix,"t":d.t.iloc[ix].to_numpy(),
                            "nid":d.nid.iloc[ix].to_numpy(),"v":logit})
        wide=frame.pivot(index="t",columns="nid",values="v")
        a=wide.to_numpy(float);rel=np.zeros_like(a)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            for j in range(a.shape[1]):
                peers=np.delete(a,j,axis=1)
                count=np.isfinite(peers).sum(axis=1)
                med=np.nanmedian(peers,axis=1)
                upper=np.nanquantile(peers,.9,axis=1)
                scale=np.maximum(upper-med,1.0)
                good=(count>=2)&np.isfinite(a[:,j])&np.isfinite(med)&np.isfinite(upper)
                rel[good,j]=np.clip((a[good,j]-med[good])/scale[good],0.,12.)
        ri=wide.index.get_indexer(frame.t);ci=wide.columns.get_indexer(frame.nid)
        assert (ri>=0).all() and (ci>=0).all()
        out[ix]=rel[ri,ci]
    return out

def variants(d,p,maps):
    spec,raw=_sources(p)
    sx=np.asarray(spec[BEHAVIOR],float)
    fx=np.asarray(raw[BEHAVIOR],float)
    fresh=sx>0.
    st=role_tail(d,sx,maps["specialist"],fresh)
    ft=role_tail(d,fx,maps["frozen"],fresh)
    peer=peer_excess(d,sx)
    transformed={
        "tail":st,
        "tail_peer25":st+.25*peer,
        "tail_peer50":st+.50*peer,
        "tail_fused25":.75*st+.25*ft,
        "tail_fused_peer":.75*st+.25*ft+.25*peer,
    }
    focus_mask=np.isin(d.role.to_numpy(),FOCUS)
    out={"v24_selected":spec}
    for name,z in transformed.items():
        q={h:np.asarray(v,float).copy() for h,v in raw.items()}
        b=q[BEHAVIOR];b[focus_mask]=z[focus_mask];q[BEHAVIOR]=b
        out[name]=q
    return out

def collapsed_result(frames,ps,cuts,name):
    cc=[];zero=None
    for d,p in zip(frames,ps):
        R.exact_equivalence(d,p,cuts,SPLIT)
        m,zero=R.collapse(d,p,cuts,SPLIT);cc.append(m)
    assert D.feasible(frames,cc,zero,RAW_CAL,NOTICE_CAL)
    r=S.result(frames,cc,zero,name)
    r["total_raw"]=sum(len(D.budget_counts(d,p,zero)[0])/D.duration(d)
                       for d,p in zip(frames,cc))
    return r

def disabled_anchor(expanded,base):
    a=dict(base)
    for role in FOCUS:
        h=BEHAVIOR+"@"+role
        a[h]=max(float(np.max(p[h])) for p in expanded)
    return a

def run_cal(root,prior24,out):
    maps=reference(root);joblib.dump(maps,out/"reference.joblib",compress=2)
    prior=json.loads((prior24/"selection.json").read_text())
    base_cut=prior["cuts"]["selected"]
    cal=[V.read(root,s) for s in CAL]
    frames=[d for d,p in cal]
    vv=[variants(d,p,maps) for d,p in cal]
    J.RAW_CAL,J.NOTICE_CAL=RAW_CAL,NOTICE_CAL
    cuts={"v24_selected":base_cut};results={};logs={}
    base=[v["v24_selected"] for v in vv]
    results["v24_selected"]=collapsed_result(frames,base,base_cut,"v24_selected")
    print("CAL_VARIANT","v24_selected",results["v24_selected"],flush=True)
    for name in CANDIDATES:
        raw=[v[name] for v in vv]
        exp=[R.expand(d,p,SPLIT) for d,p in zip(frames,raw)]
        anchor=disabled_anchor(exp,base_cut)
        c,r,log=J.choose(frames,exp,[anchor])
        cuts[name],results[name],logs[name]=c,r,log
        exact=collapsed_result(frames,raw,c,name)
        for k in ("recall","macro","worst","truthful","worst_raw","worst_notice"):
            assert np.isclose(exact[k],r[k]),(name,k,exact[k],r[k])
        print("CAL_VARIANT",name,r,flush=True)
    chosen=max(results,key=lambda n:J.quality(results[n]))
    cuts["selected"]=cuts[chosen]
    (out/"selection.json").write_text(json.dumps(dict(
        cal=CAL,test=TEST,selected=chosen,cuts=cuts,raw_cal=RAW_CAL,
        notice_cal=NOTICE_CAL,candidates=CANDIDATES,
        transform="CAL benign role-tail + same-epoch leave-self-out peer excess",
        search=logs),indent=2))
    pd.DataFrame([dict(model=n,**r) for n,r in results.items()]).to_csv(
        out/"calibration.csv",index=False)
    print("SELECTED",chosen,results[chosen],flush=True)
    return maps,cuts,chosen

def evaluate(root,prior24,out):
    maps,cuts,chosen=run_cal(root,prior24,out)
    rows=[];eps=[];alerts=[];diag=[];trans=[];frontier=[]
    for seed in TEST:
        d,p=V.read(root,seed);vv=variants(d,p,maps)
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for n in ("v24_selected",chosen):
            frontier.extend(F.role_frontier(d,vv[n][BEHAVIOR],seed,n))
        for name,c in cuts.items():
            model=chosen if name=="selected" else name
            pp=vv[model]
            R.exact_equivalence(d,pp,c,SPLIT)
            q,zero=R.collapse(d,pp,c,SPLIT)
            m,e,a=T.measure(d,q,zero,name,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a)
            diag.extend(E.diagnostics(d,q,zero,e,name,seed))
            print("TEST",seed,name,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    f=pd.DataFrame(frontier);f.to_csv(out/"role_frontier.csv",index=False)
    print("ROLE_FRONTIER\n",f.groupby(["model","raw_budget"])[
        ["episodes","shared_hits","role_hits"]].sum().reset_index().to_string(index=False),flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps);dg=pd.DataFrame(diag)
    summary=m.groupby("model").agg(
        worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
        recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),
        worst_raw=("raw_day","max"),notice_day=("notice_day","mean"),
        worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(
        episodes=("episode","count"),detected=("detected","sum"),
        recall=("detected","mean"),typed_recall=("typed","mean"),
        delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(
        macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(
        ["model","role","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    why=dg[(dg.attack=="compromise")&(dg["mode"]=="truthful")].groupby(
        ["model","reason"]).size().unstack(fill_value=0).reset_index()
    pairs=[H.paired(e,"selected","v24_selected")]
    if chosen!="tail":
        pairs.append(H.paired(e,"selected","tail"))
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),
                ("compromise_detail",comp),("alerts",pd.DataFrame(alerts)),
                ("diagnostics",dg),("truthful_misses",why),
                ("paired",pd.DataFrame(pairs)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),
          "\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE DETAIL\n",comp.to_string(index=False),
          "\nTRUTHFUL MISSES\n",why.to_string(index=False),
          "\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--prior24",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    evaluate(a.root,a.prior24,a.output)

if __name__=="__main__":main()
