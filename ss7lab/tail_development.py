"""v0.7: role-conditioned score fusion and joint constrained calibration.

Unchanged v0.5 simulation; frozen v0.5/v0.6 estimators. New reference maps
from the former calibration worlds, new CAL and TEST. No prior TEST input.
"""
import argparse,json,math,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import detectors as D
from . import temporal_development as T
from . import context_development as C
from . import normalized_development as N
from . import hybrid_development as H

REF=N.CAL
CAL=(37101,37102,37103,37104)
TEST=(37201,37202,37203,37204,37205,37206,37207,37208)
assert len(set(REF+CAL+TEST))==len(REF+CAL+TEST)
assert not set(CAL+TEST)&set(N.TRAIN+N.CAL+N.TEST+C.CAL+C.TEST+D.TRAIN+D.CAL+D.TEST+T.TEST+H.CAL+H.TEST)
ROLES=("SP","STP","SCP","IGW")
HEADS=C.HEADS
CANDIDATES=("raw_recal","role_tail","role_fused","role_generic","role_fused_generic")
RAW_RESERVE=16.
# The same raw alert / notification counting protocol as v0.6.
def report_column(c):
    if c.startswith("norm_local_"):return "norm_reported_"+c[len("norm_local_"):]
    if c.startswith("local_"):return "reported_"+c[len("local_"):]
    if c.startswith("role_"):return c
    raise ValueError("unexpected local input "+c)

def transferred(d,model):
    """Run generic behavior classifier at the coordinator on received reports.

    No direct local feature, tap, ground truth, or unavailable future input.
    Unavailable reports cannot produce a positive score in this channel.
    """
    c,m=model;mapped=[report_column(x) for x in c]
    assert set(mapped)<=set(d.columns),sorted(set(mapped)-set(d.columns))
    x=d[mapped].to_numpy(np.float32,copy=True);x[~np.isfinite(x)]=np.nan
    p=np.asarray(m.predict_proba(x)[:,1],np.float64)
    fresh=(d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy()
    p[~fresh]=0.
    assert np.isfinite(p).all()
    return p

def save_scores(root,seed,frozen_path,models,prior,out):
    old=joblib.load(frozen_path/"context.joblib")
    new={h:joblib.load(models/h/(h+".joblib")) for h in N.NEW}
    spec=json.loads((prior/"selection.json").read_text())
    d=N.load(root,seed);a=D.score(d,old)
    b=dict(a,**{h:T.predict(d,new[h]) for h in N.NEW if h!="local_extended"})
    v=dict(b)
    if spec["selected"] in ("normalized3","normalized7"):
        v["compromise_behavior"]=H.smooth(d,b["compromise_behavior"],int(spec["selected"][-1]))
    else:assert spec["selected"]=="normalized"
    p={**{"old:"+h:x for h,x in a.items()},**{"new:"+h:x for h,x in b.items()},
       **{"frozen:"+h:x for h,x in v.items()},
       "generic":transferred(d,new["local_extended"])}
    meta=d[N.META].copy();del d
    local=N.load(root,seed,True);assert local[N.META].equals(meta)
    p["local"]=T.predict(local,new["local_extended"]);del local
    assert all(len(x)==len(meta) and np.isfinite(x).all() for x in p.values())
    meta.to_pickle(out/"meta.pkl");np.savez_compressed(out/"scores.npz",**p)
    shutil.copyfile(root/f"world-{seed}"/"transport.json",out/"transport.json")
    print("SCORED",seed,len(meta),list(p),flush=True)

def read(root,seed):
    path=root/f"score-{seed}"
    d=pd.read_pickle(path/"meta.pkl")
    assert d.seed.nunique()==1 and int(d.seed.iloc[0])==seed
    with np.load(path/"scores.npz",allow_pickle=False) as z:p={k:z[k] for k in z.files}
    return d,p

def tail_map(x):
    """Conservative tied empirical survival and monotone interpolation.

    A continuous extrapolation above the reference maximum preserves ordering
    in the far tail rather than clipping all unseen scores to one value.
    This is a relative score, NOT a calibrated probability or p-value.
    """
    x=np.sort(np.asarray(x,dtype=np.float64))
    assert len(x)>=100 and np.isfinite(x).all()
    v,ix=np.unique(x,return_index=True)
    y=-np.log10((len(x)-ix+1)/(len(x)+1))
    scale=max(float(x[-1]-np.quantile(x,.99)),1e-6)
    return dict(x=v,y=y,scale=scale,n=len(x))

def transform(x,m):
    x=np.asarray(x,dtype=np.float64);v=m["x"];y=m["y"]
    return np.interp(x,v,y,left=0.)+np.maximum(x-v[-1],0.)/m["scale"]

def reference(frames,ps):
    keys=[k for k in ps[0] if not k.startswith("frozen:")]
    maps={}
    for k in keys:
        maps[k]={}
        for role in ROLES:
            chunks=[p[k][(d.episode.to_numpy()<0)&(d.role.to_numpy()==role)] for d,p in zip(frames,ps)]
            maps[k][role]=tail_map(np.concatenate(chunks))
    return maps

def by_role(d,x,m):
    out=np.full(len(d),np.nan)
    for role in ROLES:
        ix=d.role.to_numpy()==role;out[ix]=transform(x[ix],m[role])
    assert np.isfinite(out).all()
    return out

def variants(d,p,m):
    z={k:by_role(d,p[k],m[k]) for k in m}
    raw={h:p["new:"+h] for h in HEADS}
    role={h:z["new:"+h] for h in HEADS}
    fused=dict(role)
    # Independent old/new training variants; combine only weak channels.
    # No class label, attack mode, or episode information at inference.
    for h in ("irsf","sms_interception"):
        fused[h]=.75*role[h]+.25*z["old:"+h]
    fused["compromise_behavior"]=.5*role["compromise_behavior"]+.5*z["old:compromise_behavior"]
    return {"context_frozen":{h:p["old:"+h] for h in HEADS},
        "normalized_frozen":{h:p["frozen:"+h] for h in HEADS},
        "local_frozen":{"all":p["local"]},"local_role":{"all":z["local"]},
        "raw_recal":raw,"role_tail":role,"role_fused":fused,
        "role_generic":dict(role,behavior_generic=z["generic"]),
        "role_fused_generic":dict(fused,behavior_generic=z["generic"])}

def result(frames,ps,cuts,name):
    metrics=[];eps=[]
    for d,p in zip(frames,ps):
        m,e,_=T.measure(d,p,cuts,name,int(d.seed.iloc[0]));metrics.append(m);eps.extend(e)
    e=pd.DataFrame(eps);by=e.groupby("attack").detected.mean()
    c=e[(e.attack=="compromise")&(e["mode"]=="truthful")]
    return dict(recall=float(e.detected.mean()),macro=float(by.mean()),worst=float(by.min()),
        truthful=float(c.detected.mean()),worst_raw=float(max(x["raw_day"] for x in metrics)),
        worst_notice=float(max(x["notice_day"] for x in metrics)),
        feasible=bool(all(x["budget_ok"] for x in metrics)))

def objective(r):
    return (r["recall"],r["macro"],r["worst"],r["truthful"],-r["worst_raw"],-r["worst_notice"])

def calibrate(frames,ps,name):
    keys=list(ps[0]);n=len(keys)
    weights=[np.full(n,1/n)]
    # Fixed allocation family; generic is not an attack type.
    if n>1:
        for b in (.15,.30):
            w=np.full(n,(1-b)/(n-1));w[keys.index("compromise_behavior")]=b;weights.append(w)
        if "behavior_generic" in keys:
            w=np.full(n,.8/(n-1));w[keys.index("behavior_generic")]=.2;weights.append(w)
    best=None;log=[]
    for i,w in enumerate(weights):
        cuts=D.calibrate(frames,ps,w)
        r=result(frames,ps,cuts,name);assert r["feasible"]
        log.append(dict(index=i,weights=dict(zip(keys,map(float,w))),cuts=cuts,**r))
        if best is None or objective(r)>best[0]:best=(objective(r),cuts,r)
    return best[1],best[2],log

def refine(frames,ps,start,name):
    """One bounded coordinate pass; exact union and confirmation constraints.

    Candidate thresholds derived from normal order statistics on CAL only.
    Accept only genuine gains in episode recall/macro/worst and reserve 4
    raw windows/day for uncertainty. Never increase the operational budgets.
    """
    cuts=dict(start);cur=result(frames,ps,cuts,name);log=[]
    for h in cuts:
        # Fixed candidate family in units of false windows per network-day.
        vals={max(D.cut(p[h][d.episode.to_numpy()<0],b,D.duration(d))
                  for d,p in zip(frames,ps)) for b in (1,3,5,8,12,16)}
        best=None
        for v in sorted(vals,reverse=True):
            if v>=cuts[h]:continue
            q=dict(cuts);q[h]=v
            if not D.feasible(frames,ps,q,RAW_RESERVE,D.NOTICE):continue
            r=result(frames,ps,q,name)
            if objective(r)>objective(cur) and (best is None or objective(r)>objective(best[1])):
                best=(q,r)
        if best is not None:
            cuts,cur=best;log.append(dict(head=h,cuts=dict(cuts),**cur))
    assert D.feasible(frames,ps,cuts)
    return cuts,cur,log

def evaluate(root,prior5,prior6,out):
    old5=json.loads((prior5/"selection.json").read_text())["cuts"]
    old6=json.loads((prior6/"selection.json").read_text())["cuts"]
    ref=[read(root,s) for s in REF];maps=reference([d for d,p in ref],[p for d,p in ref]);del ref
    joblib.dump(maps,out/"reference.joblib",compress=2)
    cal=[read(root,s) for s in CAL];frames=[d for d,p in cal]
    ps=[variants(d,p,maps) for d,p in cal];del cal
    cuts={"context_frozen":old5["context"],"normalized_frozen":old6["selected"],
          "local_frozen":old6["local_extended"]}
    logs={};scores={}
    for n in CANDIDATES+("local_role",):
        ss=[p[n] for p in ps];c,r,log=calibrate(frames,ss,n)
        cuts[n]=c;scores[n]=r;logs[n]=log
        print("CAL_VARIANT",n,r,flush=True)
    chosen=max(CANDIDATES,key=lambda n:objective(scores[n]))
    ss=[p[chosen] for p in ps]
    refined,rr,refine_log=refine(frames,ss,cuts[chosen],chosen)
    cuts["selected"]=refined
    for p in ps:p["selected"]=p[chosen]
    calrows=[dict(model=n,**result(frames,[p[n] for p in ps],c,n)) for n,c in cuts.items()]
    assert all(x["feasible"] for x in calrows if not x["model"].endswith("_frozen"))
    pd.DataFrame(calrows).to_csv(out/"calibration.csv",index=False)
    (out/"selection.json").write_text(json.dumps(dict(reference=REF,cal=CAL,test=TEST,selected=chosen,cuts=cuts,
        candidates=logs,refinement=refine_log),indent=2))
    print("SELECTED",chosen,rr,flush=True)
    del frames,ps
    rows=[];eps=[];alerts=[];trans=[]
    for s in TEST:
        d,p=read(root,s);p=variants(d,p,maps);p["selected"]=p[chosen]
        tr=json.loads((root/f"score-{s}"/"transport.json").read_text());trans.append(tr)
        for n,c in cuts.items():
            m,e,a=T.measure(d,p[n],c,n,s);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a)
            print("TEST",s,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    detail=e[e.attack=="compromise"].groupby(["model","role","mode","severity"]).detected.agg(["count","sum","mean"]).reset_index()
    pairs=[H.paired(e,"selected",b) for b in ("local_frozen","local_role","normalized_frozen","raw_recal")]
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),("compromise",comp),
                ("compromise_detail",detail),("alerts",pd.DataFrame(alerts)),("paired",pd.DataFrame(pairs)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("score","evaluate"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--seed",type=int)
    for n in ("frozen","models","prior5","prior6"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="score":save_scores(a.root,a.seed,a.frozen,a.models,a.prior6,a.output)
    else:evaluate(a.root,a.prior5,a.prior6,a.output)
if __name__=="__main__":main()
