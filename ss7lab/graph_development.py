"""v0.11 graph-conditioned behavior and paired counterfactual audit.

Topology is static deployment metadata. Audit counters, scenario labels and
background digests never enter the classifier or online scoring.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from . import detectors as D
from . import temporal_development as T
from . import normalized_development as N
from . import tail_development as V
from . import sequential_development as S
from . import episode_development as E
from . import hybrid_development as H
from .network import OPS

TRAIN=tuple(range(41001,41009))
CAL=tuple(range(41101,41109))
TEST=tuple(range(41201,41209))
assert len(set(TRAIN+CAL+TEST))==24
assert not set(TRAIN+CAL+TEST)&set(E.TRAIN+E.CAL+E.TEST+N.TRAIN+N.CAL+N.TEST)
ARMS=("own","graph")
CANDIDATES=("frozen_recal","own","graph")
HEADS=N.HEADS

def graph_features(d,adj):
    """Causal local changes and contemporaneous one-hop report context.

    Each neighbor is aligned by epoch, missing/stale reports stay missing.
    Own-vs-neighbor changes are relative to each node's own prior hour.
    Only fresh received KIE and public topology participate.
    """
    g=D.groups(d);fresh=d.kie_received.eq(1)&d.kie_age.eq(0);out={}
    for direction in ("in","out"):
        for op in OPS:
            x=d["reported_"+direction+"_"+op].astype(float).where(fresh)
            for w in (5,20):
                cur=T.rolling(x,g,w)
                past=x.groupby(g,sort=False).shift(w)
                mu=T.rolling(past,g,120,min_periods=30)
                sd=T.rolling(past,g,120,"std",30)
                z=((cur-mu)/np.sqrt(sd*sd+.05**2)).clip(-20,20).where(fresh)
                wide=pd.DataFrame({"n":d.nid,"t":d.t,"z":z}).pivot(index="t",columns="n",values="z")
                nodes=list(wide);mat=wide.to_numpy(float)
                peer=np.full_like(mat,np.nan);hi=np.full_like(mat,np.nan);support=np.zeros_like(mat)
                for j,n in enumerate(nodes):
                    ix=[nodes.index(k) for k in adj[str(n)] if k in nodes and k!=n]
                    if not ix:continue
                    a=mat[:,ix];ok=np.isfinite(a);cnt=ok.sum(1)
                    peer[:,j]=np.divide(np.nansum(a,axis=1),cnt,out=np.full(len(a),np.nan),where=cnt>0)
                    hi[:,j]=np.divide(((a>2)&ok).sum(1),cnt,out=np.full(len(a),np.nan),where=cnt>0)
                    support[:,j]=cnt
                ix=wide.index.get_indexer(d.t);jx=wide.columns.get_indexer(d.nid)
                assert (ix>=0).all() and (jx>=0).all()
                stem=f"graph_{direction}_{op}_{w}"
                p=peer[ix,jx]
                out[stem+"_own"]=z.to_numpy(np.float32)
                out[stem+"_mean"]=p.astype(np.float32)
                out[stem+"_contrast"]=(z.to_numpy()-p).astype(np.float32)
                out[stem+"_high"]=hi[ix,jx].astype(np.float32)
                out[stem+"_support"]=support[ix,jx].astype(np.float32)
    return pd.concat([d,pd.DataFrame(out,index=d.index)],axis=1)

def load(root,seed,arm="graph"):
    path=root/f"world-{seed}"
    # Extract only adjacency, not audit or episode labels, for graph context.
    adj=json.loads((path/"transport.json").read_text())["adjacency"]
    d=N.load(root,seed)
    return graph_features(d,adj) if arm=="graph" else d

def columns(d,arm):
    c=N.cols(d,"compromise_behavior")
    # Same own-history features in both arms. Exclude old cross-node deltas
    # from both, so the sole difference is the new graph evidence.
    c=[x for x in c if "peerdelta" not in x]
    own=[x for x in d if x.startswith("graph_") and x.endswith("_own")]
    c+=own
    if arm=="graph":c += [x for x in d if x.startswith("graph_") and not x.endswith("_own")]
    assert c and not any(x.startswith(("local_","tap_")) for x in c)
    assert not set(c)&set(N.META)
    return c

def fit(root,out,arm):
    X=[];Y=[];W=[];cols=None
    for s in TRAIN:
        d=load(root,s);c=columns(d,arm)
        if cols is None:cols=c
        assert c==cols
        y=T.truth(d,"compromise_behavior").astype(bool);ok=T.usable(d,"compromise_behavior")
        pos=np.flatnonzero(y&ok);neg=np.flatnonzero(~y&ok)
        normal=neg[d.episode.to_numpy()[neg]<0];other=neg[d.episode.to_numpy()[neg]>=0]
        ix=np.sort(np.r_[pos,other,np.random.default_rng(s).choice(normal,min(12000,len(normal)),replace=False)])
        yy=y[ix];q=d.iloc[ix];w=np.ones(len(ix))
        counts=q.loc[yy,"episode"].value_counts()
        w[yy]=1/q.loc[yy,"episode"].map(counts).to_numpy()
        w[yy]/=w[yy].sum();w[~yy]/=w[~yy].sum()
        X.append(q[c].to_numpy(np.float32));Y.append(yy.astype(int));W.append(w)
        print("SAMPLE",arm,s,len(ix),int(yy.sum()),flush=True);del d,q
    x=np.concatenate(X);y=np.concatenate(Y);w=np.concatenate(W);w*=len(w)/w.sum();del X,Y,W
    x[~np.isfinite(x)]=np.nan
    model=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=40,
        l2_regularization=9,learning_rate=.07,early_stopping=False,random_state=41000)
    model.fit(x,y,sample_weight=w);joblib.dump((cols,model),out/(arm+".joblib"),compress=2)
    (out/"features.json").write_text(json.dumps(dict(arm=arm,train=TRAIN,features=cols),indent=2))
    print("FIT",arm,len(x),len(cols),flush=True)

def score(root,seed,frozen,models,prior,graphmodels,out):
    V.save_scores(root,seed,frozen,models,prior,out)
    d,p=V.read(out.parent,seed)
    q=load(root,seed);assert q[N.META].equals(d)
    for arm in ARMS:
        a=T.predict(q,joblib.load(graphmodels/arm/(arm+".joblib")))
        a[~(q.kie_received.eq(1)&q.kie_age.eq(0)).to_numpy()]=0.
        p["graph:"+arm]=a
    np.savez_compressed(out/"scores.npz",**p)
    print("GRAPH_SCORED",seed,len(d),flush=True)

def variants(p):
    old={h:p["frozen:"+h] for h in HEADS}
    return {"normalized_frozen":old,"frozen_recal":old,"local_frozen":{"all":p["local"]},
            "local_recal":{"all":p["local"]},
            "own":dict(old,compromise_behavior=p["graph:own"]),
            "graph":dict(old,compromise_behavior=p["graph:graph"])}

def audit_pair(root,seed,actual,control,d,p,cuts,chosen):
    """Retrospective paired audit on frozen evaluation policy.

    Only exogenous background plans match exactly. Transport outcomes and
    other observations may differ as a consequence of removing injection.
    """
    assert actual["background_digest"]==control["background_digest"]
    assert actual["adjacency"]==control["adjacency"]
    cd,c=V.read(root/"control",seed)
    assert d[["nid","t","role"]].equals(cd[["nid","t","role"]])
    assert len(control["suppressed"])==8
    q=variants(p)[chosen];cq=variants(c)[chosen]
    u=np.maximum.reduce(list(D.margins_for(q,cuts).values()))
    cu=np.maximum.reduce(list(D.margins_for(cq,cuts).values()))
    rows=[]
    for eid,g in d[(d.attack=="compromise")&(d["mode"]=="truthful")].groupby("episode"):
        ix=g.index.to_numpy();a=actual["audit"][str(eid)]
        assert int(eid) in control["suppressed"]
        assert (cd.loc[ix,"episode"]<0).all()
        delivered=[int(a.get("epoch:"+str(t),0)) for t in g.t]
        rows.append(dict(seed=seed,episode=int(eid),role=g.role.iloc[0],severity=float(g.severity.iloc[0]),
            windows=len(ix),offered=a.get("offered",0),started=a.get("started",0),
            completed=a.get("completed",0),failed=a.get("failed",0),target_hop_messages=sum(delivered),
            target_windows=int(np.count_nonzero(delivered)),crossed=int((u[ix]>0).any()),
            control_crossed=int((cu[ix]>0).any()),max_margin=float(u[ix].max()),
            control_max_margin=float(cu[ix].max()),median_margin_delta=float(np.median(u[ix]-cu[ix])),
            background_match=True))
    return rows

def evaluate(root,prior,out):
    saved=json.loads((prior/"selection.json").read_text())["cuts"]
    cuts={"normalized_frozen":saved["selected"],"local_frozen":saved["local_extended"]}
    cal=[V.read(root,s) for s in CAL];frames=[d for d,p in cal];ps=[variants(p) for d,p in cal];del cal
    logs={};results={}
    for n in CANDIDATES+("local_recal",):
        cuts[n],results[n],logs[n]=E.choose(frames,[p[n] for p in ps],n)
        print("CAL_VARIANT",n,results[n],flush=True)
    chosen=max(CANDIDATES,key=lambda n:S.objective(results[n]));cuts["selected"]=cuts[chosen]
    (out/"selection.json").write_text(json.dumps(dict(train=TRAIN,cal=CAL,test=TEST,selected=chosen,cuts=cuts,search=logs),indent=2))
    print("SELECTED",chosen,results[chosen],flush=True);del frames,ps
    rows=[];eps=[];alerts=[];diag=[];trans=[];audit=[]
    for s in TEST:
        d,raw=V.read(root,s);p=variants(raw);p["selected"]=p[chosen]
        tr=json.loads((root/f"score-{s}"/"transport.json").read_text())
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        ctl=json.loads((root/"control"/f"score-{s}"/"transport.json").read_text())
        audit.extend(audit_pair(root,s,tr,ctl,d,raw,cuts["selected"],chosen))
        for n,c in cuts.items():
            m,e,a=T.measure(d,p[n],c,n,s);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a);diag.extend(E.diagnostics(d,p[n],c,e,n,s))
            print("TEST",s,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps);dg=pd.DataFrame(diag);a=pd.DataFrame(audit)
    sel=e[(e.model=="selected")&(e.attack=="compromise")&(e["mode"]=="truthful")]
    a=a.merge(sel[["seed","episode","detected"]],on=["seed","episode"],validate="one_to_one")
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    why=dg[(dg.attack=="compromise")&(dg["mode"]=="truthful")].groupby(["model","reason"]).size().unstack(fill_value=0).reset_index()
    impact=a.groupby(["severity","role"]).agg(episodes=("episode","count"),detected=("detected","sum"),
        offered=("offered","sum"),target_hop_messages=("target_hop_messages","sum"),
        target_windows=("target_windows","sum"),crossed=("crossed","sum"),control_crossed=("control_crossed","sum"),
        median_delta=("median_margin_delta","median")).reset_index()
    pairs=[H.paired(e,"graph","own")]+[H.paired(e,"selected",b) for b in ("local_recal","normalized_frozen","frozen_recal")]
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),("compromise",comp),
                ("alerts",pd.DataFrame(alerts)),("diagnostics",dg),("truthful_misses",why),("audit_pairs",a),
                ("audit_by_role_severity",impact),("paired",pd.DataFrame(pairs)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nTRUTHFUL_MISSES\n",why.to_string(index=False),
          "\nAUDIT\n",impact.to_string(index=False),"\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("train","score","evaluate"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--arm",choices=ARMS);p.add_argument("--seed",type=int)
    for n in ("frozen","models","prior","graphmodels"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="train":fit(a.root,a.output,a.arm)
    elif a.mode=="score":score(a.root,a.seed,a.frozen,a.models,a.prior,a.graphmodels,a.output)
    else:evaluate(a.root,a.prior,a.output)
if __name__=="__main__":main()
