"""Frozen decision-level factorial ablation of the actually evaluated V28.
No model fit, no threshold selection, no new data generation."""
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from . import v28_technical_correlation as V
from . import v27_fault_calibration as V27
from . import operational_validation as O
from . import degradation_evidence as H

FACTORS=("v23_score","direct_policy","rescue_fault","rescue_link","rescue_config","rescue_report",
         "veto","typed_config","typed_report","typed_link","edge_probe","edge_retention")
N=len(FACTORS);FULL=(1<<N)-1
METRICS=("technical_hits","episode_hits","node_fault_hits","node_fp","all_node_fp","edge_fp","edge_tp","attack_hits")
def bit(mask,name):return bool(mask&(1<<FACTORS.index(name)))
def node_decision(mask,x):
    n=len(x["v23_score"]);a=np.zeros(n,bool)
    for h in ("v23_score","direct_policy"):
        if bit(mask,h):a|=x[h]
    if bit(mask,"veto"):a&=~x["veto"]
    for h in ("rescue_fault","rescue_link","rescue_config","rescue_report"):
        if bit(mask,h):a|=x[h]
    return a
def edge_decision(mask,x):
    if not bit(mask,"edge_probe"):return np.zeros_like(x["edge_probe"])
    return x["edge_retention"] if bit(mask,"edge_retention") else x["edge_probe"]
def coverage(mask,node,x,fi,kind,matched0,matched3):
    a=node[fi].copy()
    if bit(mask,"typed_config"):a|=x["typed_config"][fi]&(kind=="service_config_fault")
    if bit(mask,"typed_report"):a|=x["typed_report"][fi]&(kind=="report_freeze")
    # Typed link symptom is a separately emitted diagnostic channel.
    # V28's published coverage uses physical edge, not this node hypothesis.
    if bit(mask,"edge_probe"):a|=matched3 if bit(mask,"edge_retention") else matched0
    return a
def shapley(a):
    a=np.asarray(a,float);res=np.zeros((N,a.shape[1]))
    for j in range(N):
        b=1<<j
        for m in range(1<<N):
            if m&b:continue
            k=m.bit_count()
            res[j]+=(a[m|b]-a[m])/(N*math.comb(N-1,k))
    np.testing.assert_allclose(res.sum(axis=0),a[FULL]-a[0],rtol=0,atol=1e-6)
    return res
def evaluate(path,s,c,model,cal,reference,refcal,prevcal,out):
    d,m=V.load(path,s,c);b,tr=V.trained(model,m)
    r=json.loads((cal/"calibration.json").read_text())
    assert r["training_hash"]==H.sha(model/"training.json") and r["model_hash"]==tr["model_hash"]
    assert r["test"]==list(V.TEST) and r["cal"]==list(V.CAL)
    assert r["trial"] is None and r["selected"] is None and r["edge_window"]==3
    old,par0,rh=V.reference_scores(d,m,reference,refcal)
    prior,h,tc=V.previous_params(prevcal,model,tr)
    assert rh==r["reference_hashes"] and prior==r["previous_params"] and h==r["previous_calibration_hash"]
    assert tc==r["type_cuts"]
    scores=V.predict(d,b)
    strength=np.maximum.reduce([scores[h] for h in V.CHANNELS])
    x={"v23_score":old>par0["cut"],"direct_policy":d.policy_warning.to_numpy(bool),
       "veto":(~V.protected(d))&(scores["any"]<prior["veto_cut"])&(strength<prior["veto_cut"])}
    for k,h in zip(("rescue_fault","rescue_link","rescue_config","rescue_report"),V.CHANNELS):
        x[k]=scores[h]>prior["cuts"][h]
    assert prior["policy_windows"]==0 and not par0["keep_report"]
    for k,h in zip(("typed_config","typed_report","typed_link"),V.TYPED):
        x[k]=V.typed_channel(d,scores,h,r["typed"][h]["params"])
    e,truth=V.read_edges(path,m)
    x["edge_probe"]=e.confirmed.to_numpy(bool);x["edge_retention"]=V.edge_hold(e,3)
    et=truth.failed.eq(1).to_numpy()
    assert V.P.confusion(et,x["edge_retention"])==m["edge"]["retention_options"]["3"]
    attack=d.attack.ne("normal").to_numpy();fault=d.fault.ne("none").to_numpy();normal=~(attack|fault)
    fi=np.flatnonzero(fault);kind=d.fault.to_numpy()[fi]
    # Ground-truth association is strictly evaluation-only, same as V28.
    z=d.iloc[fi];eid=pd.factorize(pd.MultiIndex.from_frame(z[["seed","nid","fault_episode","fault"]]))[0]
    ne=int(eid.max()+1);matched0=np.zeros(len(fi),bool);matched3=matched0.copy()
    ed=e.set_index(["seed","u","v","t"])
    ed["hold"]=x["edge_retention"]
    topo=V.Topology(s)
    for n,g in z[z.fault.eq("link_failure")].groupby("nid"):
        u,v=sorted((int(n),min(topo.adj[int(n)])))
        keys=pd.MultiIndex.from_arrays([np.full(len(g),s),np.full(len(g),u),np.full(len(g),v),g.t.to_numpy()],names=ed.index.names)
        t=ed.reindex(keys)
        assert t.confirmed.notna().all()
        ix=np.searchsorted(fi,g.index.to_numpy())
        matched0[ix]=t.confirmed.to_numpy(bool);matched3[ix]=t.hold.to_numpy(bool)
    full=node_decision(FULL,x)
    np.testing.assert_array_equal(full,V27.apply(d,old,par0,scores,prior))
    expected=V.correlate_for_evaluation(d,e,x["edge_retention"],full,{h:x[k] for k,h in zip(("typed_config","typed_report","typed_link"),V.TYPED)})
    expected_hits=sum(z["union_hits"] for z in expected)
    # All factorial combinations; operational notification counts only
    # for full, empty, single components and leave-one-out arms.
    special={0,FULL}|{1<<j for j in range(N)}|{FULL^(1<<j) for j in range(N)}
    # Precompute physical confusion for the three possible edge states.
    ec={0:(0,0),1:(int((x["edge_probe"]&~et).sum()),int((x["edge_probe"]&et).sum())),
        2:(int((x["edge_retention"]&~et).sum()),int((x["edge_retention"]&et).sum()))}
    vals=np.empty((1<<N,len(METRICS)),np.int64);details={}
    support=V.supported(d)
    for mask in range(1<<N):
        node=node_decision(mask,x)
        cov=coverage(mask,node,x,fi,kind,matched0,matched3)
        nh=node[fi]
        emitted=node.copy()
        for h in ("typed_config","typed_report","typed_link"):
            if bit(mask,h):emitted|=x[h]
        nfp=int((node&normal).sum());afp=int((emitted&normal).sum())
        ep=int(np.count_nonzero(np.bincount(eid,weights=cov,minlength=ne)))
        ef,etp=ec[0 if not bit(mask,"edge_probe") else 2 if bit(mask,"edge_retention") else 1]
        vals[mask]=(int(cov.sum()),ep,int(nh.sum()),nfp,afp,ef,etp,int((node&attack).sum()))
        if mask in special:
            notified=O.notify(d,O.confirm(d,node))
            enot=O.notify(d,O.confirm(d,emitted))
            details[str(mask)]=dict(by_fault={h:dict(hits=int((cov&(kind==h)).sum()),total=int((kind==h).sum())) for h in sorted(set(kind))},
                unsupported=int((notified&~support).sum()),all_node_unsupported=int((enot&~support).sum()))
    assert int(vals[FULL,0])==expected_hits
    # Independent type assertions measured against all other causes.
    typed={h:V.P.confusion(V.target(d,h),x[k]) for k,h in zip(("typed_config","typed_report","typed_link"),V.TYPED)}
    den=dict(technical_hits=int(fault.sum()),episode_hits=ne,node_fault_hits=int(fault.sum()),
        node_fp=int(normal.sum()),all_node_fp=int(normal.sum()),edge_fp=int((~et).sum()),edge_tp=int(et.sum()),attack_hits=int(attack.sum()))
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/"coalitions.npy",vals,allow_pickle=False)
    res=dict(seed=s,condition=c,den=den,details=details,typed=typed,manifest=m["fusion_hash"],
        model=tr["model_hash"],calibration=H.sha(cal/"calibration.json"),reference=rh)
    (out/"summary.json").write_text(json.dumps(res))
    print("ABLATION_WORLD",s,c,dict(zip(METRICS,map(int,vals[FULL]))),flush=True)

def aggregate(root,out):
    out.mkdir(parents=True,exist_ok=True)
    tables=[];effects=[];bykind=[];typed=[];ops=[];coalitions=[];interactions=[]
    for c in V.CONDITIONS:
        paths=[root/f"ablation-{s}-{c}" for s in V.TEST]
        rr=[json.loads((p/"summary.json").read_text()) for p in paths]
        assert [x["seed"] for x in rr]==list(V.TEST) and all(x["condition"]==c for x in rr)
        for k in ("model","calibration","reference"):assert all(x[k]==rr[0][k] for x in rr)
        vv=np.stack([np.load(p/"coalitions.npy",allow_pickle=False) for p in paths])
        den=np.array([[x["den"][h] for h in METRICS] for x in rr])
        total=vv.sum(axis=0);dd=den.sum(axis=0)
        phi=np.stack([shapley(a) for a in vv])
        rng=np.random.default_rng(116401)
        ix=np.concatenate([rng.choice([i for i,s in enumerate(V.TEST) if V.index(s)%6==j],size=(10000,2),replace=True) for j in range(6)],axis=1)
        bootden=den[ix].sum(axis=1)
        arms=[("empty",0),("full",FULL),("v23a",3)]
        arms += [("only_"+h,1<<j) for j,h in enumerate(FACTORS)]
        arms += [("without_"+h,FULL^(1<<j)) for j,h in enumerate(FACTORS)]
        for name,mask in arms:
            rec=dict(condition=c,arm=name,mask=mask)
            for k,h in enumerate(METRICS):
                rec[h]=int(total[mask,k]);rec[h+"_rate"]=float(total[mask,k]/dd[k])
            tables.append(rec)
            if str(mask) in rr[0]["details"]:
                for h in sorted(set().union(*(x["details"][str(mask)]["by_fault"] for x in rr))):
                    z=[x["details"][str(mask)]["by_fault"].get(h,dict(hits=0,total=0)) for x in rr]
                    tp=sum(v["hits"] for v in z);n=sum(v["total"] for v in z)
                    bykind.append(dict(condition=c,arm=name,kind=h,tp=tp,total=n,recall=tp/n))
                ops.append(dict(condition=c,arm=name,unsupported=sum(x["details"][str(mask)]["unsupported"] for x in rr),
                    all_node_unsupported=sum(x["details"][str(mask)]["all_node_unsupported"] for x in rr)))
        for j,h in enumerate(FACTORS):
            delta=vv[:,FULL]-vv[:,FULL^(1<<j)]
            dboot=delta[ix].sum(axis=1)/bootden
            pboot=phi[:,j][ix].sum(axis=1)/bootden
            for k,m in enumerate(METRICS):
                effects.append(dict(condition=c,component=h,metric=m,leave_one_out_count=int(delta[:,k].sum()),
                    leave_one_out_pp=float(100*delta[:,k].sum()/dd[k]),loo_ci95=(100*np.quantile(dboot[:,k],[.025,.975])).tolist(),
                    shapley_count=float(phi[:,j,k].sum()),shapley_pp=float(100*phi[:,j,k].sum()/dd[k]),
                    shapley_ci95=(100*np.quantile(pboot[:,k],[.025,.975])).tolist()))
        for i in range(N):
            for j in range(i+1,N):
                a=1<<i;b=1<<j
                inter=total[FULL]-total[FULL^a]-total[FULL^b]+total[FULL^a^b]
                interactions.append(dict(condition=c,a=FACTORS[i],b=FACTORS[j],technical_hits=int(inter[0]),node_fp=int(inter[3]),all_node_fp=int(inter[4])))
        for h in V.TYPED:
            typed.append(dict(condition=c,kind=h,**V.V22.add_conf([x["typed"][h] for x in rr])))
        for mask,z in enumerate(total):
            coalitions.append(dict(condition=c,mask=mask,**{h:int(v) for h,v in zip(METRICS,z)}))
    for name,rows in (("ablation",tables),("effects",effects),("by_fault",bykind),("typed",typed),("notifications",ops),("coalitions",coalitions),("interactions",interactions)):
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    (out/"summary.json").write_text(json.dumps(dict(factors=FACTORS,metrics=METRICS,arms=tables,effects=effects,by_fault=bykind,typed=typed,notifications=ops),indent=2))
    print("ABLATION_FULL",json.dumps([z for z in tables if z["arm"] in ("full","empty","v23a")]),flush=True)
    print("ABLATION_EFFECTS",json.dumps([z for z in effects if z["metric"] in ("technical_hits","node_fp","all_node_fp","edge_fp")]),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("evaluate","aggregate"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--condition",choices=V.CONDITIONS)
    for h in ("input","model","calibration","reference","reference-calibration","previous-calibration","out"):p.add_argument("--"+h,type=Path)
    a=p.parse_args()
    if a.mode=="evaluate":evaluate(a.input,a.seed,a.condition,a.model,a.calibration,a.reference,a.reference_calibration,a.previous_calibration,a.out)
    else:aggregate(a.input,a.out)
if __name__=="__main__":main()
