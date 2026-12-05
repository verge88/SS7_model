"""Post-test descriptive error decomposition. Never called by fit/calibrate."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from . import v25_role_calibration as V

def counts(mask, old, new, positive):
    mask=np.asarray(mask,dtype=bool)
    old=np.asarray(old,dtype=bool)
    new=np.asarray(new,dtype=bool)
    if not positive:
        old,new=~old,~new
    return dict(observations=int(mask.sum()),correct_v23a=int((mask&old).sum()),
        correct_v25=int((mask&new).sum()),recovered=int((mask&~old&new).sum()),
        regressed=int((mask&old&~new).sum()))

def analyze(d):
    old=d.baseline_decision.ne(0);new=d.candidate_decision.ne(0)
    normal=d.attack.eq("normal")&d.fault.eq("none")
    rows=[]
    def add(family,kind,mask,positive):
        rows.append(dict(family=family,kind=kind,positive=positive,**counts(mask,old,new,positive)))
    for field,negative in (("attack","normal"),("fault","none")):
        for kind in sorted(set(d[field])- {negative}):
            add(field,kind,d[field].eq(kind),True)
    add("joint","attack_only",d.attack.ne("normal")&d.fault.eq("none"),True)
    add("joint","fault_only",d.attack.eq("normal")&d.fault.ne("none"),True)
    add("joint","mixed",d.attack.ne("normal")&d.fault.ne("none"),True)
    add("joint","normal",normal,False)
    for role in sorted(d.role.unique()):
        add("normal_by_role",role,normal&d.role.eq(role),False)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=[]
    for seed in V.TEST:
        for condition in V.CONDITIONS:
            path=a.input/f"v25-result-{seed}-{condition}"/"predictions.csv.gz"
            d=pd.read_csv(path,usecols=["seed","role","attack","fault","baseline_decision","candidate_decision"])
            assert d.seed.eq(seed).all()
            rows.extend(dict(seed=seed,condition=condition,**x) for x in analyze(d))
    x=pd.DataFrame(rows)
    a.out.mkdir(parents=True,exist_ok=True)
    x.to_csv(a.out/"error_by_world.csv",index=False)
    y=x.groupby(["condition","family","kind","positive"],as_index=False)[["observations","correct_v23a","correct_v25","recovered","regressed"]].sum()
    assert (y.correct_v25-y.correct_v23a==y.recovered-y.regressed).all()
    y["error_rate_v23a"]=1-y.correct_v23a/y.observations.replace(0,np.nan)
    y["error_rate_v25"]=1-y.correct_v25/y.observations.replace(0,np.nan)
    y.to_csv(a.out/"error_by_kind.csv",index=False)
    print("V25_ERROR_BY_KIND\n"+y.to_string(index=False),flush=True)

if __name__=="__main__":main()
