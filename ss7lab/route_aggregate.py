"""Pair V7 arms only after exact common input/output checks."""
import argparse,hashlib,json
from pathlib import Path
import pandas as pd
import joblib
from . import route_diagnosis as V7
from . import fault_diagnosis_health as V2

ARMS=("without_route","with_route")
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def run(root,arm,out):
    seeds=V7.TRAIN+V7.CAL+V7.TEST
    assert {p.name for p in root.iterdir() if p.is_dir()}==set(map(str,seeds))
    source={}
    for seed in seeds:
        p=root/str(seed)
        source[str(seed)]={k:sha(p/k) for k in ("data.pkl","columns.json","transport.json","edges.csv")}
        assert len(json.loads((p/"columns.json").read_text()))==355
    out.mkdir(parents=True,exist_ok=True)
    (out/"source.json").write_text(json.dumps(source,indent=2))
    V7.evaluate(root,out,arm)
def merge(root,out):
    ds=[root/("v7-arm-"+a) for a in ARMS]
    sources=[json.loads((d/"source.json").read_text()) for d in ds];assert sources[0]==sources[1]
    reports=[json.loads((d/"summary.json").read_text()) for d in ds]
    assert all(set(r["arms"])=={a} for r,a in zip(reports,ARMS))
    for k in ("splits","physical","truth_order","decision_order","memory_transport","route_transport"):
        assert reports[0][k]==reports[1][k],k
    summary=reports[0];summary["arms"].update(reports[1]["arms"]);summary["source"]=sources[0]
    ps=[pd.read_csv(d/"predictions.csv") for d in ds]
    common=[c for c in ps[0] if c in ps[1]]
    assert set(V2.META)<=set(common)
    pd.testing.assert_frame_equal(ps[0][common],ps[1][common],check_exact=True)
    second=ps[1].drop(columns=common);assert all(c.startswith("with_route_") for c in second)
    models={}
    for a,d in zip(ARMS,ds):
        b=joblib.load(d/"models.joblib");assert set(b)=={a}
        assert len(b[a]["columns"])==(347 if a=="without_route" else 355)
        assert b[a]["thresholds"]==summary["arms"][a]["thresholds"]
        models.update(b)
    out.mkdir(parents=True,exist_ok=True)
    pd.concat([ps[0],second],axis=1).to_csv(out/"predictions.csv",index=False)
    joblib.dump(models,out/"models.joblib",compress=2)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print("V7",json.dumps(summary,indent=2),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("run","merge"),required=True)
    p.add_argument("--arm",choices=ARMS);p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.mode=="run":
        assert a.arm;run(a.input,a.arm,a.out)
    else:merge(a.input,a.out)
if __name__=="__main__":main()
