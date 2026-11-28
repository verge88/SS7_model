"""v0.23: causal covariance-adjusted link template scoring.

An independent diagnostic frontier is computed AFTER selection using test
labels, never as deployed thresholds. No change to KIE or scenarios.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .network import Topology,OPS
from . import detectors as D
from . import temporal_development as T
from . import normalized_development as N
from . import tail_development as V
from . import episode_development as E
from . import sequential_development as S
from . import joint_development as J
from . import hybrid_development as H
from . import topology_development as P
from . import evidence_development as Q

CAL=tuple(range(53101,53109))
TEST=tuple(range(53201,53209))
assert len(set(CAL+TEST))==16
assert not set(CAL+TEST)&set(P.CAL+P.TEST+N.TRAIN+N.CAL+N.TEST)
HEADS=N.HEADS
CANDIDATES=("joint_frozen","star","path","whiten")
RAW_CAL=12.
NOTICE_CAL=1.5
HISTORY=240
BLOCK=20
GAP=20
SHRINK=.5
MISSING=P.MISSING

def covariance(ref):
    """Fixed shrinkage estimate; unavailable entries centered at zero.
    Reference rows precede the entire scored block. Covariance floor I
    gives positive definiteness even for collinear or inactive links."""
    a=np.asarray(ref,float)
    ok=np.isfinite(a)
    n=ok.sum(axis=0)
    mu=np.divide(np.where(ok,a,0.).sum(axis=0),n,out=np.zeros(a.shape[1]),where=n>0)
    b=np.where(ok,a-mu,0.)
    c=b.T@b/max(len(b)-1,1)
    return (1-SHRINK)*c+SHRINK*np.eye(a.shape[1])

def whiten_projection(z,w):
    """Covariance-adjusted matched filter, updated every BLOCK epochs.
    For missing current links use the corresponding restricted covariance
    and template; require 60% of original squared template support.
    Exact masking for the score, not a reconstruction of missing data."""
    z=np.asarray(z,float);w=np.asarray(w,float)
    full=(w*w).sum(axis=0)
    out=np.full((len(z),w.shape[1]),np.nan)
    for start in range(0,len(z),BLOCK):
        stop=min(start+BLOCK,len(z))
        end=max(start-GAP,0);begin=max(end-HISTORY,0)
        ref=z[begin:end]
        if len(ref)<60:continue
        c=covariance(ref);cur=z[start:stop]
        masks,inv=np.unique(np.isfinite(cur),axis=0,return_inverse=True)
        for k,mask in enumerate(masks):
            if not mask.any():continue
            rows=np.flatnonzero(inv==k)
            a=w[mask];support=(a*a).sum(axis=0)
            good=(support>=.6*full)&(support>0)
            if not good.any():continue
            u=np.linalg.solve(c[np.ix_(mask,mask)],a[:,good])
            den=np.sqrt(np.maximum((a[:,good]*u).sum(axis=0),1e-12))
            out[np.ix_(start+rows,np.flatnonzero(good))]=cur[rows][:,mask]@u/den
    return out

def topology_scores(topo,links,counts):
    nodes,star,path=P.templates(topo,links)
    result={k:np.full((len(counts),len(nodes)),MISSING,float) for k in ("star","path","whiten")}
    for j in range(len(OPS)):
        for w in P.WINDOWS:
            z=P.residuals(counts[:,:,j],w)
            for name,q in (("star",P.projection(z,star[j])),("path",P.projection(z,path[j])),
                           ("whiten",whiten_projection(z,path[j]))):
                result[name]=np.maximum(result[name],np.where(np.isfinite(q),q,MISSING))
    return nodes,result

def score(root,seed,frozen,models,prior,out):
    Q.score(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed)
    with np.load(root/f"world-{seed}"/"link_reports.npz",allow_pickle=False) as z:
        links=z["links"];counts=z["counts"]
    topo=Topology(seed)
    assert np.array_equal(links,np.asarray(sorted(topo.links),np.int32))
    assert counts.shape==(int(d.t.max())+1,len(links),len(OPS))
    nodes,res=topology_scores(topo,links,counts)
    ni=pd.Index(nodes).get_indexer(d.nid);ti=d.t.to_numpy(int)
    assert (ni>=0).all()
    for name,x in res.items():
        q=x[ti,ni].copy();q[~p["fresh"].astype(bool)]=MISSING
        p["covariance:"+name]=q
    np.savez_compressed(out/"scores.npz",**p)
    print("COVARIANCE_SCORED",seed,len(d),counts.shape,flush=True)

def variants(p):
    old={h:np.asarray(p["frozen:"+h],np.float64) for h in HEADS}
    return {"normalized_frozen":old,"v11_frozen":old,"v14_frozen":old,
        "joint_frozen":old,**{n:dict(old,compromise_behavior=p["covariance:"+n]) for n in ("star","path","whiten")},
        "local_frozen":{"all":p["local"]},"local_recal":{"all":p["local"]}}

def optimistic_frontier(d,x,seed,model):
    """TEST-ONLY diagnostic. At each budget, compute the lowest single
    per-world threshold satisfying raw negative-window count. Ignore
    competing channels, notice limit and cooldown. Count only complete
    same-episode persistence blocks. This is an upper bound FOR THIS SCORE
    under a single fixed threshold and raw budget, not for other detectors.
    Never returns a threshold to calibration or deployment."""
    x=np.asarray(x,float);ids=d.episode.to_numpy();neg=ids<0
    z=D.confirmation(d,x)
    good=np.zeros(len(d),bool);k=D.PERSIST
    if len(d)>=k:
        win=np.lib.stride_tricks.sliding_window_view(ids,k)
        good[k-1:]=(win[:,-1]>=0)&(win==win[:,-1,None]).all(axis=1)
    q=d.loc[good & d.attack.eq("compromise").to_numpy() & d["mode"].eq("truthful").to_numpy(),["episode","role"]].copy()
    q["peak"]=z[q.index]
    # Include episodes without a complete block as undetected.
    ep=d.loc[d.attack.eq("compromise")&d["mode"].eq("truthful"),["episode","role"]].drop_duplicates()
    peak=q.groupby("episode").peak.max()
    ep["peak"]=ep.episode.map(peak).fillna(-np.inf)
    records=[]
    for budget in (0.,5.,12.,20.,50.,100.):
        cut=D.cut(x[neg],budget,D.duration(d))
        raw=int((x[neg]>cut).sum())
        assert raw<=int(np.floor(budget*D.duration(d)+1e-10))
        for role,g in ep.groupby("role"):
            records.append(dict(seed=seed,model=model,raw_budget=budget,role=role,episodes=len(g),
                hits=int((g.peak>cut).sum()),raw=raw))
    return records

def run_cal(root,prior,prior11,prior14,out):
    saved=json.loads((prior/"selection.json").read_text())["cuts"]
    v11=json.loads((prior11/"selection.json").read_text())["cuts"]
    v14=json.loads((prior14/"selection.json").read_text())["cuts"]
    cuts={"normalized_frozen":saved["selected"],"v11_frozen":v11["selected"],
          "v14_frozen":v14["selected"],"local_frozen":saved["local_extended"]}
    cal=[V.read(root,s) for s in CAL];frames=[d for d,p in cal];ps=[variants(p) for d,p in cal];del cal
    J.RAW_CAL,J.NOTICE_CAL=RAW_CAL,NOTICE_CAL
    logs={};results={}
    for n in CANDIDATES:
        ss=[p[n] for p in ps]
        anchors=[cuts[x] for x in ("normalized_frozen","v11_frozen","v14_frozen")]
        if n!="joint_frozen":
            # Other channels share the frozen score scale; the replaced
            # behavior head starts disabled instead of reusing its threshold.
            anchors=[dict(c,compromise_behavior=max(float(np.max(p["compromise_behavior"])) for p in ss)) for c in anchors]
        cuts[n],results[n],logs[n]=J.choose(frames,ss,anchors)
        print("CAL_VARIANT",n,results[n],flush=True)
    cuts["local_recal"],_,logs["local_recal"]=E.choose(frames,[p["local_recal"] for p in ps],"local_recal")
    for n in ("normalized_frozen","v11_frozen","v14_frozen"):
        ss=[p[n] for p in ps];c=cuts[n]
        r=S.result(frames,ss,c,n)
        r["total_raw"]=sum(len(D.budget_counts(d,p,c)[0])/D.duration(d) for d,p in zip(frames,ss))
        if D.feasible(frames,ss,c,RAW_CAL,NOTICE_CAL):results[n]=r
    chosen=max(results,key=lambda n:J.quality(results[n]));cuts["selected"]=cuts[chosen]
    (out/"selection.json").write_text(json.dumps(dict(cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs,
        raw_cal=RAW_CAL,notice_cal=NOTICE_CAL),indent=2))
    print("SELECTED",chosen,results[chosen],flush=True)
    return cuts,chosen

def evaluate(root,prior,prior11,prior14,out):
    cuts,selected=run_cal(root,prior,prior11,prior14,out)
    rows=[];eps=[];alerts=[];diag=[];trans=[];frontier=[]
    for seed in TEST:
        d,p=V.read(root,seed);vv=variants(p);vv["selected"]=vv[selected]
        for n in CANDIDATES:
            frontier.extend(optimistic_frontier(d,vv[n]["compromise_behavior"],seed,n))
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for n,c in cuts.items():
            pp=vv[n]
            m,e,a=T.measure(d,pp,c,n,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a);diag.extend(E.diagnostics(d,pp,c,e,n,seed))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    f=pd.DataFrame(frontier);f.to_csv(out/"diagnostic_frontier.csv",index=False)
    fa=f.groupby(["model","raw_budget","role"])[["episodes","hits"]].sum().reset_index()
    fa["recall"]=fa.hits/fa.episodes
    print("DIAGNOSTIC_FRONTIER\n",fa.to_string(index=False),flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps);dg=pd.DataFrame(diag)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    why=dg[(dg.attack=="compromise")&(dg["mode"]=="truthful")].groupby(["model","reason"]).size().unstack(fill_value=0).reset_index()
    pairs=[H.paired(e,"whiten","path"),H.paired(e,"whiten","joint_frozen")]+[H.paired(e,"selected",b) for b in ("local_recal","v14_frozen")]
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
    for n in ("frozen","models","prior","prior11","prior14"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="score":score(a.root,a.seed,a.frozen,a.models,a.prior,a.output)
    else:evaluate(a.root,a.prior,a.prior11,a.prior14,a.output)
if __name__=="__main__":main()
