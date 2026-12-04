"""Resume V6 on exact original data, one arm per job. No new model selection."""
import argparse,hashlib,json
from pathlib import Path
import pandas as pd
import joblib
from . import memory_diagnosis as V6
from . import fault_diagnosis_health as V2

ARMS=("without_memory","with_memory")
FILES=("data.pkl","columns.json","transport.json","edges.csv")
SOURCE=Path(__file__).resolve().parents[1]/"docs"/"memory-resume-source.json"

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def verify(root):
    source=json.loads(SOURCE.read_text())
    seeds=V6.TRAIN+V6.CAL+V6.TEST
    assert set(source["artifacts"])==set(map(str,seeds))
    assert {p.name for p in root.iterdir() if p.is_dir()}==set(map(str,seeds))
    source["file_sha256"]={}
    for seed in seeds:
        p=root/str(seed)
        source["file_sha256"][str(seed)]={k:sha(p/k) for k in FILES}
        d=pd.read_pickle(p/"data.pkl")
        assert d.seed.nunique()==1 and int(d.seed.iloc[0])==seed
        assert len(json.loads((p/"columns.json").read_text()))==347
        assert not d.duplicated(["seed","nid","t"]).any()
        assert d.fault.eq("memory_leak").any()
    return source

def run(root,arm,out):
    source=verify(root)
    out.mkdir(parents=True,exist_ok=True)
    (out/"source.json").write_text(json.dumps(source,indent=2))
    V6.evaluate(root,out,arm)

def merge(root,out):
    dirs=[root/("v6-resume-"+a) for a in ARMS]
    sources=[json.loads((d/"source.json").read_text()) for d in dirs]
    assert sources[0]==sources[1]
    reports=[json.loads((d/"summary.json").read_text()) for d in dirs]
    assert all(set(r["arms"])=={a} for r,a in zip(reports,ARMS))
    for k in ("splits","physical","truth_order","decision_order","memory_transport"):
        assert reports[0][k]==reports[1][k],k
    summary=reports[0]
    summary["arms"].update(reports[1]["arms"])
    summary["source"]=sources[0]
    predictions=[pd.read_csv(d/"predictions.csv") for d in dirs]
    common=[c for c in predictions[0] if c in predictions[1]]
    assert set(V2.META)<=set(common)
    pd.testing.assert_frame_equal(predictions[0][common],predictions[1][common],check_exact=True)
    second=predictions[1].drop(columns=common)
    assert all(c.startswith("with_memory_") for c in second)
    merged=pd.concat([predictions[0],second],axis=1)
    models={}
    for a,d in zip(ARMS,dirs):
        b=joblib.load(d/"models.joblib")
        assert set(b)=={a}
        assert len(b[a]["columns"])==(340 if a=="without_memory" else 347)
        assert b[a]["thresholds"]==summary["arms"][a]["thresholds"]
        models.update(b)
    out.mkdir(parents=True,exist_ok=True)
    merged.to_csv(out/"predictions.csv",index=False)
    joblib.dump(models,out/"models.joblib",compress=2)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print("RESUMED",json.dumps(summary,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("run","merge"),required=True)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="run":
        assert a.arm is not None
        run(a.input,a.arm,a.out)
    else:merge(a.input,a.out)
if __name__=="__main__":main()
