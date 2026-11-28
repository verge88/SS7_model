"""Paired hierarchical / flat / local monitoring ablation, v0.36.

Only the research-layer monitoring topology is changed. The network engine,
defensive workload surrogates, scenario seeds, observation degradation and
processor telemetry are unchanged. No operational SS7 payloads are used.
"""
import argparse,json,tempfile
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from . import expanded_multiseed as E
from . import simulator as S
from . import monitor as M
from . import detectors as D
from . import ml_baseline_benchmark as B
from . import hybrid_cascade_benchmark as C
from . import irsf_development as Q
from . import normalized_development as N
from . import rolecut_development as R
from .network import Topology

ARMS=("flat","local","local_no_proc")
PHASES=E.TRAIN_PHASES+E.CAL_PHASES+("test",)
SCORE_PHASES=E.CAL_PHASES+("test",)
FULL="Hybrid HGB-KIE"
FLAT="Hybrid HGB-KIE Flat"
NOPEER="Hybrid HGB-KIE No Peer"
LOCAL="Hybrid HGB Local"
NOPROC="Hybrid HGB Local No Processor"
HGBLOCAL="HGB Local"
HGBFULL="HGB + KIE"
NAMES=(FULL,FLAT,NOPEER,LOCAL,NOPROC,HGBLOCAL,HGBFULL)

class FlatMonitor(M.Hierarchy):
    """One direct collector at an existing STP; no regional relay.
    Keep the KIE format/authentication and link transport exactly as before.
    The collector's own observation uses a local (zero-hop) exchange.
    Keep the same 5-ms final handoff to the coordinator as the full arm.
    """
    def poll(self,epoch,claimed):
        self.fresh={};self.rtt={};self.local=claimed
        m=self.e.topo.masters[(self.seed%100-1)%3]
        for n in self.e.topo.monitored:
            self.issued+=1
            self.e.at(self.e.now+.002*n,self._request,n,m,epoch,claimed[n])

class LocalMonitor(M.Hierarchy):
    """Same local measurements and report distortion, but no polling or KIE."""
    def poll(self,epoch,claimed):
        self.fresh={};self.rtt={};self.local=claimed

def transport(d,m,arch,run,phase):
    s=int(m["seed"]);topo=Topology(s)
    counts=d.groupby("nid").kie_received.sum()
    if arch=="hier":
        owner=topo.owner
    elif arch=="flat":
        owner={n:topo.masters[(s%100-1)%3] for n in topo.monitored}
    else:owner={}
    load={}
    for n,v in counts.items():
        if int(n) in owner:
            k=owner[int(n)];load[k]=load.get(k,0)+int(v)
    # This is successful report count, not measured CPU load.
    return dict(seed=s,run=run,phase=phase,architecture=arch,
        nodes=len(topo.monitored),collectors=len(set(owner.values())),
        polls=m["polls"],received=m["received"],
        delivery=100*m["received"]/m["polls"] if m["polls"] else np.nan,
        mean_rtt_ms=1000*d.kie_rtt.mean() if m["polls"] else np.nan,
        p95_rtt_ms=1000*d.kie_rtt.quantile(.95) if m["polls"] else np.nan,
        wire_mb=m["kie_wire_bytes"]/1e6,management_mb=m["management_bytes"]/1e6,
        max_kie_util_pct=100*m["max_kie_util"],max_total_util_pct=100*m["max_total_util"],
        max_collector_reports=max(load.values(),default=0),
        data_drops=m["drops"].get("data",0),data_hops=m["sent_hops"].get("data",0),
        background_digest=m["background_digest"])

def simulate_pair(original,run,phase,out):
    s=E.seed_for(run,phase);profile=E.profile_for(run,phase)
    q=original/f"world-{s}"
    prior=json.loads((q/"transport.json").read_text())
    truth=json.loads((q/"truth.json").read_text())
    d0=pd.read_pickle(q/"observed.pkl")
    meta=d0[N.META].copy()
    tr=[transport(d0,prior,"hier",run,phase)];del d0
    assert prior["seed"]==s and prior["profile"]==profile
    assert prior["node_processing"] and prior["processing_telemetry"]
    old=S.Hierarchy
    try:
        for name,cls in (("flat",FlatMonitor),("local",LocalMonitor)):
            S.Hierarchy=cls
            d,eps,m=S.simulate(s,hours=24,profile=profile,replay=True,node_processing=True,processing_telemetry=True)
            assert m["background_digest"]==prior["background_digest"],(s,name)
            assert [asdict(x) for x in eps]==truth
            pd.testing.assert_frame_equal(meta,d[N.META],check_dtype=True)
            if name=="local":
                assert m["polls"]==m["received"]==m["kie_wire_bytes"]==m["management_bytes"]==0
                assert not d.kie_received.any()
            tr.append(transport(d,m,name,run,phase))
            p=out/name/f"world-{s}";p.mkdir(parents=True)
            d.to_pickle(p/"observed.pkl");(p/"truth.json").write_text(json.dumps(truth))
            (p/"transport.json").write_text(json.dumps(m))
            print("SIM",run,phase,name,m["polls"],m["received"],m["kie_wire_bytes"],flush=True)
            del d,eps,m
    finally:S.Hierarchy=old
    pd.DataFrame(tr).to_csv(out/f"transport-{run}-{phase}.csv",index=False)

def local_columns(c):
    # The report-only transformation is recomputed from the current local
    # observation, then restricted to own-node features. No KIE, zone, peer,
    # tap, label, node ID, seed or time inputs are exposed.
    z=[k for k in c if k.startswith(("reported_","norm_reported_","role_")) and not k.endswith("_peerdelta")]
    assert z and not any(k.startswith(("peer_","zone_","kie_","tap_")) for k in z)
    return z

def load(root,run,phase,arm):
    s=E.seed_for(run,phase);arch="flat" if arm=="flat" else "local"
    if arch=="flat":
        d=Q.load(root/arch,s);cols=B.full_columns(d)
    else:
        raw=pd.read_pickle(root/arch/f"world-{s}"/"observed.pkl")
        assert not raw.kie_received.any()
        # Copy only the local agent's own measured/claimed values. The
        # reported_* names are an internal adapter for the existing causal
        # transformations; the dummy freshness flags never enter the model.
        original_cols=[k for k in raw if k.startswith("reported_")]
        for k in original_cols:
            src="local_"+k[len("reported_"):]
            assert src in raw,src
            raw[k]=raw[src]
        raw["kie_received"]=1;raw["kie_age"]=0
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/f"world-{s}";p.mkdir();raw.to_pickle(p/"observed.pkl")
            del raw
            d=Q.load(Path(tmp),s)
        cols=local_columns(B.full_columns(d))
        if arm=="local_no_proc":cols=C.no_proc(cols)
        assert not any(k.startswith(("peer_","zone_","kie_","tap_")) or k.endswith("_peerdelta") for k in cols)
        if arm=="local_no_proc":assert not any("proc_" in k or k.startswith("processor_") for k in cols)
        # Restore the actual lack of KIE for exported metadata. Local
        # specialists do not require a report-delivery gate.
        d["kie_received"]=0;d["kie_age"]=np.nan
    meta=d[N.META].copy();meta["kie_received"]=d.kie_received.to_numpy();meta["kie_age"]=d.kie_age.to_numpy()
    return meta,B.array(d,cols),cols

def fit(root,run,arm,out):
    xs=[];ys=[];ws=[];cols=None
    for phase in E.TRAIN_PHASES:
        d,x,c=load(root,run,phase,arm)
        if cols is None:cols=c
        assert cols==c
        ix,y,w=E.sample(d,E.seed_for(run,phase),normal=2500)
        xs.append(x[ix]);ys.append(y);ws.append(w)
        del d,x
    x=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(ws)
    del xs,ys,ws
    im=SimpleImputer(strategy="median",keep_empty_features=True).fit(x)
    x=im.transform(x).astype(np.float32,copy=False)
    seed=68000+run;comp=(y==B.LABELS.index("compromise")).astype(int)
    main=E.fit_est(E.hgb(seed),x,y,w)
    sk=C.specialist(cols);ki=[cols.index(k) for k in sk]
    assert ki
    roles={}
    for role in R.ROLES:
        ix=np.flatnonzero(x[:,cols.index("role_"+role)]==1)
        assert len(np.unique(comp[ix]))==2
        roles[role]=E.fit_est(E.hgb(seed+1),x[ix][:,ki],comp[ix],w[ix])
    joblib.dump(dict(cols=cols,im=im,main=main,roles=roles,ki=ki),out/"model.joblib",compress=2)
    (out/"features.json").write_text(json.dumps(dict(arm=arm,main=cols,specialist=sk,rows=len(y)),indent=2))
    print("FIT",run,arm,len(y),len(cols),len(sk),flush=True)

def prob(model,a):
    return np.concatenate([model.predict_proba(a[i:i+4096]) for i in range(0,len(a),4096)])

def predict(d,x,b,arm):
    x=b["im"].transform(x).astype(np.float32,copy=False)
    v=prob(b["main"],x);assert v.shape[1]==len(B.LABELS)
    p={h:v[:,i].astype(float) for i,h in enumerate(B.LABELS) if i}
    sp=np.zeros(len(d))
    fresh=(d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy() if arm=="flat" else np.ones(len(d),bool)
    for role in R.ROLES:
        ix=np.flatnonzero(d.role.eq(role).to_numpy()&fresh)
        if len(ix):sp[ix]=prob(b["roles"][role],x[ix][:,b["ki"]])[:,1]
    p["compromise_behavior"]=sp
    assert all(np.isfinite(v).all() for v in p.values())
    return p

def score(root,models,run,arm,chunk,out):
    b=joblib.load(models/"model.joblib")
    for phase in SCORE_PHASES[3*chunk:3*chunk+3]:
        d,x,c=load(root,run,phase,arm);assert c==b["cols"]
        p=predict(d,x,b,arm);del x
        q=out/phase;q.mkdir()
        d.to_pickle(q/"meta.pkl");np.savez_compressed(q/"scores.npz",**p)
        print("SCORED",run,arm,phase,len(d),flush=True)

def read(root,run,arm,phase):
    q=root/f"ablation-score-{run}-{arm}-{SCORE_PHASES.index(phase)//3}"/phase
    d=pd.read_pickle(q/"meta.pkl")
    assert d.seed.nunique()==1 and int(d.seed.iloc[0])==E.seed_for(run,phase)
    with np.load(q/"scores.npz",allow_pickle=False) as z:p={h:z[h] for h in z.files}
    return d,p

def measure(d,p,c,name,run,hybrid):
    r,e,_=E.measure(d,p,c,FULL if hybrid else HGBFULL,run)
    r["name"]=name;e["model"]=name
    return r,e

def evaluate_generic(cal,read_test,run,name,out,include_main=False):
    frames=[d for d,p in cal];ps=[p for d,p in cal]
    main=[{k:v for k,v in p.items() if k!="compromise_behavior"} for p in ps]
    base=E.calibrate(frames,main,HGBFULL)
    cut=E.calibrate(frames,ps,FULL,base)
    del cal,frames,ps,main
    (out/"cuts.json").write_text(json.dumps(dict(run=run,name=name,main=base,hybrid=cut,
         train_seeds=[E.seed_for(run,k) for k in E.TRAIN_PHASES],
         cal_seeds=[E.seed_for(run,k) for k in E.CAL_PHASES],test_seed=E.seed_for(run,"test")),indent=2))
    d,p=read_test()
    r,e=measure(d,p,cut,name,run,True);rows=[r];eps=[e]
    if include_main:
        r,e=measure(d,{k:v for k,v in p.items() if k!="compromise_behavior"},base,HGBLOCAL,run,False)
        rows.append(r);eps.append(e)
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)
    pd.concat(eps,ignore_index=True).to_csv(out/"episodes.csv",index=False)
    for r in rows:print("TEST",run,r["name"],r["episode_recall"],r["f1"],r["raw_day"],r["notice_day"],r["budget_ok"],flush=True)

def evaluate(root,run,arm,out):
    cal=[read(root,run,arm,k) for k in E.CAL_PHASES]
    name={"flat":FLAT,"local":LOCAL,"local_no_proc":NOPROC}[arm]
    evaluate_generic(cal,lambda:read(root,run,arm,"test"),run,name,out,arm=="local")

def peer_read(root,run,phase):
    d,p=E.read_scores(root,run,phase)
    return d,dict(p["HGB (no peer)"],compromise_behavior=p[FULL]["compromise_behavior"])

def peer(root,models,run,out):
    # The original no-peer multiclass HGB already used the matching ablated
    # inputs and was trained on the same samples. Role specialists have no
    # peer/zone/transport features, hence their frozen weights are identical
    # to this feature ablation. Recalibrate the combined heads on CAL only.
    b=joblib.load(models/"models.joblib")
    c=b["cols"];keep=B.columns_for(c,"hgb_report_only")
    sk=[c[k] for k in b["ki"]]
    assert set(sk)<=set(keep)
    assert not any(k.startswith(("peer_","zone_")) or k.endswith("_peerdelta") for k in keep)
    (out/"features.json").write_text(json.dumps(dict(main=keep,specialist=sk),indent=2))
    cal=[peer_read(root,run,k) for k in E.CAL_PHASES]
    evaluate_generic(cal,lambda:peer_read(root,run,"test"),run,NOPEER,out)

def main():
    a=argparse.ArgumentParser()
    a.add_argument("command",choices=("simulate","fit","score","evaluate","peer"))
    a.add_argument("--root",type=Path,required=True);a.add_argument("--models",type=Path)
    a.add_argument("--run",type=int,choices=E.RUNS,required=True);a.add_argument("--phase",choices=PHASES)
    a.add_argument("--arm",choices=ARMS);a.add_argument("--chunk",type=int,choices=(0,1,2))
    a.add_argument("--output",type=Path,required=True)
    q=a.parse_args();q.output.mkdir(parents=True,exist_ok=True)
    if q.command=="simulate":simulate_pair(q.root,q.run,q.phase,q.output)
    elif q.command=="fit":fit(q.root,q.run,q.arm,q.output)
    elif q.command=="score":score(q.root,q.models,q.run,q.arm,q.chunk,q.output)
    elif q.command=="evaluate":evaluate(q.root,q.run,q.arm,q.output)
    else:peer(q.root,q.models,q.run,q.output)
if __name__=="__main__":main()
