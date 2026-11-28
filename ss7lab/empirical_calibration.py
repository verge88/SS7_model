"""v0.37: partial empirical calibration of completed-call holding times.

No private operator records, real attack traces or real KIE observations.
The empirical targets are published CDF knots from Bolotin (1994), Table I.
Other historical measurements are reference checks, not fitted targets.
"""
import argparse,json,sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.special import ndtr
from scipy.optimize import differential_evolution
from . import expanded_multiseed as E
from . import simulator as S
from . import ml_baseline_benchmark as B
from . import rolecut_development as R

# Table I: two distinct one-hour residential completed-call samples.
KNOTS=np.array([3,5,10,20,30,60,120,300,1800,3600],float)
CDF148=np.array([3.3,4.6,8.6,21.6,32.5,52.6,71.5,86.4,99.7,100.0])/100
CDF315=np.array([2.4,3.5,8.4,20.2,27.1,43.5,58.4,74.9,96.4,99.5])/100
FIT=np.array([0,2,4,6,7,8]);CHECK=np.array([1,3,5,9])
MEAN148=148.
# 1990–93 SS7 access links to end offices, busiest-hour utilization,
# Duffy et al. Table 1. These are contextual checks, not targets.
ACCESS_HOUR_REF=np.array([32.,7.,14.,6.])
CONDITIONS=("weak","zero","background")

def seed_for(run,phase):
    assert run in E.RUNS and phase in E.PHASES
    return 70000+100*E.PHASES.index(phase)+run

def activate():
    E.seed_for=seed_for

def cdf(p,x):
    a,m1,s1,m2,s2=p
    l=np.log10(x)
    return a*ndtr((l-m1)/s1)+(1-a)*ndtr((l-m2)/s2)

def mean(p):
    a,m1,s1,m2,s2=p
    k=np.log(10.)
    return a*np.exp(k*m1+.5*(k*s1)**2)+(1-a)*np.exp(k*m2+.5*(k*s2)**2)

def baseline_cdf(x):
    y=ndtr(np.log(x/70.)/.8)
    return np.where(x<5,0.,np.where(x>=600,1.,y))

def objective(p):
    error=cdf(p,KNOTS[FIT])-CDF148[FIT]
    return float(np.mean(error**2)+.04*(np.log(mean(p)/MEAN148))**2+max(0.,p[1]-p[3])**2)

def calibrate(out):
    z=differential_evolution(objective,[(.03,.97),(.3,2.1),(.12,1.),(1.5,3.3),(.12,1.)],
        seed=37001,maxiter=300,popsize=16,tol=1e-8,polish=True,workers=1)
    p=z.x;assert np.isfinite(p).all()
    base=baseline_cdf(KNOTS);pred=cdf(p,KNOTS)
    def mae(a,b):return float(np.mean(np.abs(a-b)))
    result=dict(parameters=p.tolist(),objective=float(z.fun),converged=bool(z.success),mean_seconds=mean(p),
        fit_mae_before=mae(base[FIT],CDF148[FIT]),fit_mae_after=mae(pred[FIT],CDF148[FIT]),
        holdout_mae_before=mae(base[CHECK],CDF148[CHECK]),holdout_mae_after=mae(pred[CHECK],CDF148[CHECK]),
        other_sample_mae_before=mae(base,CDF315),other_sample_mae_after=mae(pred,CDF315),
        source="Bolotin, IEEE JSAC 12(3), 1994, Table I (148 s sample); 315 s sample not fitted",
        warning="Published rounded summary points, not raw records; fit and held-out knots share one sample.")
    (out/"calibration.json").write_text(json.dumps(result,indent=2))
    pd.DataFrame(dict(seconds=KNOTS,empirical_148=CDF148,empirical_315=CDF315,original=base,calibrated=pred,
        purpose=np.where(np.isin(np.arange(len(KNOTS)),FIT),"fit","holdout"))).to_csv(out/"empirical_cdf.csv",index=False)
    print("CALIBRATION",json.dumps(result),flush=True)

def sampler(config):
    a,m1,s1,m2,s2=json.loads(config.read_text())["parameters"]
    def draw(rng):
        m,s=(m1,s1) if rng.random()<a else (m2,s2)
        return float(10.**rng.normal(m,s))
    return draw

def simulate(seed,profile,config,condition="nominal",attack=True,audit=False):
    draw=None if condition=="original" else sampler(config)
    scale={"weak":.25,"zero":0.}.get(condition,1.)
    return S.simulate(seed,hours=24,attack=attack,profile=profile,replay=True,node_processing=True,
        processing_telemetry=True,holding_sampler=draw,processor_extra_scale=scale,
        benign_processor_noise=condition=="background",calibration_audit=audit)

def save_world(d,eps,m,out):
    out.mkdir(parents=True,exist_ok=True)
    d.to_pickle(out/"observed.pkl")
    (out/"truth.json").write_text(json.dumps([asdict(x) for x in eps]))
    (out/"transport.json").write_text(json.dumps(m,indent=2))

def world(run,phase,config,out):
    s=seed_for(run,phase);d,eps,m=simulate(s,E.profile_for(run,phase),config)
    save_world(d,eps,m,out/f"world-{s}")
    print("WORLD",run,phase,s,len(d),flush=True)

def validate(run,config,out):
    # Independent simulation seeds, no attacks, never used in fitting or
    # classifier development. Both arms share topology and offered workload.
    seed=72000+run;profile=E.PROFILES[(run-1)%3]
    rows=[];curves=[];digest=None;truth=None
    for cond in ("original","nominal"):
        d,eps,m=simulate(seed,profile,config,cond,False,True)
        if digest is None:digest=m["background_digest"];truth=[asdict(x) for x in eps]
        else:
            assert digest==m["background_digest"]
            assert truth==[asdict(x) for x in eps]
        a=np.array(m.pop("holding_draws"),float);h=a[:,0];w=a[:,1]
        assert len(h)>100 and (h>0).all() and (w>0).all()
        f=np.array([np.sum(w[h<=t])/w.sum() for t in KNOTS])
        for j,t in enumerate(KNOTS):
            curves.append(dict(run=run,seed=seed,condition=cond,seconds=t,cdf=f[j],empirical_148=CDF148[j],empirical_315=CDF315[j]))
        u=np.asarray(m.pop("hourly_access_util"),float)
        assert len(u)>0
        # Max hourly utilization of an individual directed SP-STP link:
        # data only; historical percentages have different link populations.
        peak=float(u[:,3].max()*100)
        rows.append(dict(run=run,seed=seed,profile=profile,condition=cond,
            draws=len(h),weighted_calls=w.sum(),mean_holding=np.average(h,weights=w),
            fit_mae=np.mean(np.abs(f[FIT]-CDF148[FIT])),
            holdout_mae=np.mean(np.abs(f[CHECK]-CDF148[CHECK])),
            other_sample_mae=np.mean(np.abs(f-CDF315)),peak_access_hour_pct=peak,
            max_total_util_pct=100*m["max_total_util"],
            kie_delivery_pct=100*m["received"]/m["polls"],digest=digest))
        del d,eps,m
    pd.DataFrame(rows).to_csv(out/"validation.csv",index=False)
    pd.DataFrame(curves).to_csv(out/"validation_cdf.csv",index=False)
    print("VALIDATION",run,rows,flush=True)

def sensitivity(run,condition,config,models,reference,out):
    activate();s=seed_for(run,"test");p=E.profile_for(run,"test")
    d,eps,m=simulate(s,p,config,condition)
    original=json.loads((reference/f"world-{s}"/"transport.json").read_text())
    assert m["background_digest"]==original["background_digest"]
    assert [asdict(x) for x in eps]==json.loads((reference/f"world-{s}"/"truth.json").read_text())
    save_world(d,eps,m,out/f"world-{s}");del d,eps,m
    d,x,c=E.load(out,run,"test")
    b=joblib.load(models/"models.joblib");assert c==b["cols"]
    x=b["im"].transform(x).astype(np.float32,copy=False)
    e=b["est"]
    def prob(model,a):
        return np.concatenate([model.predict_proba(a[i:i+4096]) for i in range(0,len(a),4096)])
    v=prob(e["HGB + KIE"],x)
    main={h:v[:,i].astype(float) for i,h in enumerate(B.LABELS) if i}
    sp=np.zeros(len(d));fresh=(d.kie_received.eq(1)&d.kie_age.eq(0)).to_numpy()
    for role in R.ROLES:
        ix=np.flatnonzero(d.role.eq(role).to_numpy()&fresh)
        if len(ix):sp[ix]=prob(e["role_"+role],x[ix][:,b["ki"]])[:,1]
    cuts=json.loads((reference/"selection.json").read_text())["cuts"]
    rows=[];ep=[]
    for name,q in (("HGB + KIE",main),("Hybrid HGB-KIE",dict(main,compromise_behavior=sp))):
        r,z,_=E.measure(d,q,cuts[name],name,run)
        r["condition"]=condition;z["condition"]=condition
        rows.append(r);ep.append(z)
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False);pd.concat(ep).to_csv(out/"episodes.csv",index=False)
    # Only metrics are uploaded; no need to retain a second full observation.
    print("SENSITIVITY",run,condition,[(r["name"],r["episode_recall"],r["rec_truthful"],r["budget_ok"]) for r in rows],flush=True)

def main():
    if len(sys.argv)>1 and sys.argv[1]=="benchmark":
        activate();sys.argv.pop(1);E.main();return
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("calibrate","world","validate","sensitivity"))
    p.add_argument("--run",type=int,choices=E.RUNS);p.add_argument("--phase",choices=E.PHASES)
    p.add_argument("--condition",choices=CONDITIONS);p.add_argument("--config",type=Path)
    p.add_argument("--models",type=Path);p.add_argument("--reference",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.command=="calibrate":calibrate(a.output)
    elif a.command=="world":world(a.run,a.phase,a.config,a.output)
    elif a.command=="validate":validate(a.run,a.config,a.output)
    else:sensitivity(a.run,a.condition,a.config,a.models,a.reference,a.output)

if __name__=="__main__":main()
