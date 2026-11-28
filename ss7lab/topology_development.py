"""v0.22: topology-conditioned excess-traffic template matching.

Only provisioned topology and counters already in fresh KIE. The template
is a uniform lawful-route prior, not a reconstruction of actual attack
routes. No labels, episode IDs, tap or audit counters are scoring inputs.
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
from . import rank_development as R
from . import evidence_development as Q

CAL=tuple(range(52101,52109))
TEST=tuple(range(52201,52209))
assert len(set(CAL+TEST))==16
assert not set(CAL+TEST)&set(R.TRAIN+R.CAL+R.TEST+Q.REF+Q.CAL+Q.TEST+N.TRAIN+N.CAL+N.TEST)
HEADS=N.HEADS
CANDIDATES=("joint_frozen","star","path")
RAW_CAL=12.
NOTICE_CAL=1.5
WINDOWS=(5,20)
MISSING=-1e6

def templates(topo,links):
    """Static route incidence under uniform admissible endpoints and both
    provisioned route alternatives. No actual traffic or episode metadata.
    Include forward and reverse symbolic transaction message counts."""
    nodes=sorted(topo.monitored);lookup={tuple(k):i for i,k in enumerate(links)}
    sp=[n for n in topo.ends if topo.nodes[n].role=="SP"]
    scp=[n for n in topo.ends if topo.nodes[n].role=="SCP"]
    sources=sp+topo.external
    mats=[]
    for op in OPS:
        voice=op in ("voice","intl_voice");dest=sources if voice else scp
        w=np.zeros((len(links),len(nodes)),float);num=np.zeros(len(nodes),float)
        for a in sources:
            for b in dest:
                if a==b:continue
                external=a in topo.external or b in topo.external
                if voice and external!=(op=="intl_voice"):continue
                for choice in (0,1):
                    forward=topo.path(a,b,choice=choice);reverse=topo.path(b,a,choice=choice)
                    if not forward or not reverse:continue
                    col=np.array([n in forward or n in reverse for n in nodes],float)
                    if not col.any():continue
                    for path,multiplicity in ((forward,2 if voice else 1),(reverse,3 if voice else 1)):
                        for u,v in zip(path,path[1:]):
                            w[lookup[u,v]]+=multiplicity*col
                    num+=col
        w=np.divide(w,num[None,:],out=np.zeros_like(w),where=num[None,:]>0)
        mats.append(w)
    route=np.stack(mats)
    # Identical local incident-link baseline; restrict to the same service
    # support as the route template, so impossible service/node pairs stay off.
    star=np.array([[float(n in tuple(k)) for n in nodes] for k in links])
    star=np.broadcast_to(star,route.shape).copy()
    star*= (route.sum(axis=1,keepdims=True)>0)
    return nodes,star,route

def residuals(count,w):
    """Causal disjoint current and historical windows. Robustness floor is
    fixed; missing reports are not zero traffic. No cross-world fitting."""
    x=pd.DataFrame(np.log1p(np.asarray(count,float)))
    current=x.rolling(w,min_periods=max(3,w//2)).mean()
    prior=x.shift(w)
    mu=prior.rolling(120,min_periods=30).mean()
    sd=prior.rolling(120,min_periods=30).std()
    return ((current-mu)/np.sqrt(sd*sd+.15**2)).where(x.notna()).to_numpy(float)

def projection(z,w):
    """Normalized weighted projection of excess counts onto a candidate
    footprint, using only observed edges. Require >=60% squared-weight
    support. Do not convert missing counters into positive evidence."""
    ok=np.isfinite(z);v=np.where(ok,z,0.)
    denom=ok.astype(float)@(w*w);full=(w*w).sum(axis=0)
    good=(denom>=.6*full[None,:])&(denom>0)
    return np.divide(v@w,np.sqrt(denom),out=np.full_like(denom,np.nan),where=good)

def topology_scores(topo,links,counts):
    nodes,star,path=templates(topo,links)
    result={k:np.full((len(counts),len(nodes)),MISSING,float) for k in ("star","path")}
    for j in range(len(OPS)):
        for w in WINDOWS:
            z=residuals(counts[:,:,j],w)
            for name,m in (("star",star[j]),("path",path[j])):
                p=projection(z,m)
                result[name]=np.maximum(result[name],np.where(np.isfinite(p),p,MISSING))
    return nodes,result

def score(root,seed,frozen,models,prior,out):
    Q.score(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed)
    with np.load(root/f"world-{seed}"/"link_reports.npz",allow_pickle=False) as z:
        links=z["links"];counts=z["counts"]
    # Reconstruct the provisioned network configuration only, not the
    # workload RNG or episode schedule. A real deployment supplies topology.
    topo=Topology(seed)
    assert np.array_equal(links,np.asarray(sorted(topo.links),np.int32))
    assert counts.shape==(int(d.t.max())+1,len(links),len(OPS))
    nodes,res=topology_scores(topo,links,counts)
    assert set(nodes)==set(d.nid)
    ni=pd.Index(nodes).get_indexer(d.nid);ti=d.t.to_numpy(int)
    for name,x in res.items():
        q=x[ti,ni].copy();q[~p["fresh"].astype(bool)]=MISSING
        p["topology:"+name]=q
    np.savez_compressed(out/"scores.npz",**p)
    print("TOPOLOGY_SCORED",seed,len(d),counts.shape,flush=True)

def variants(p):
    old={h:np.asarray(p["frozen:"+h],np.float64) for h in HEADS}
    return {"normalized_frozen":old,"v11_frozen":old,"v14_frozen":old,
        "joint_frozen":old,"star":dict(old,compromise_behavior=p["topology:star"]),
        "path":dict(old,compromise_behavior=p["topology:path"]),
        "local_frozen":{"all":p["local"]},"local_recal":{"all":p["local"]}}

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
    rows=[];eps=[];alerts=[];diag=[];trans=[]
    for seed in TEST:
        d,p=V.read(root,seed);vv=variants(p);vv["selected"]=vv[selected]
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for n,c in cuts.items():
            pp=vv[n]
            m,e,a=T.measure(d,pp,c,n,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a);diag.extend(E.diagnostics(d,pp,c,e,n,seed))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps);dg=pd.DataFrame(diag)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    why=dg[(dg.attack=="compromise")&(dg["mode"]=="truthful")].groupby(["model","reason"]).size().unstack(fill_value=0).reset_index()
    pairs=[H.paired(e,"path","star"),H.paired(e,"path","joint_frozen")]+[H.paired(e,"selected",b) for b in ("local_recal","v14_frozen")]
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
