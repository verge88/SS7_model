"""Ten independent repetitions of the exact locked V37 validation protocol.

The only differences from v37_final_validation are disjoint simulation
seeds, capture of threshold-sweep counts (evaluation only), and per-run
output directories. Do not retrain the released detector.
"""
import argparse,json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import v37_final_validation as F

REPETITIONS=tuple(range(1,11))
BASE_CAL=F.CAL
BASE_TEST=F.TEST
BASE_NOVEL=F.NOVEL.copy()
BASE_NEW=F.NEW
# Well separated from every historical seed and from other repetitions.
def mapped(rep,seed):
    if rep not in REPETITIONS or seed not in BASE_NEW:
        raise ValueError((rep,seed))
    return seed+10000+1000*rep

def registry(rep):
    cal=tuple(mapped(rep,s) for s in BASE_CAL)
    test=tuple(mapped(rep,s) for s in BASE_TEST)
    novel={h:tuple(mapped(rep,s) for s in seeds) for h,seeds in BASE_NOVEL.items()}
    new=cal+test+tuple(s for ss in novel.values() for s in ss)
    assert len(set(new))==96 and not set(new)&set(F.V.CAL+F.V.CERT+F.V.DEV+BASE_NEW)
    return cal,test,novel,new

def configure(rep):
    F.CAL,F.TEST,F.NOVEL,F.NEW=registry(rep)
    F.activate_worlds()

# Strict exceedance with the same causal provisional-alarm gate.
# Counts, not score arrays, are retained. The curve is conditional on
# the fixed gate and must not be presented as an unrestricted ROC.
GRID=np.unique(np.r_[-1.,0.,np.linspace(.001,.99,250),np.linspace(.9901,1.,100)])
def sweep(truth,gate,score,thresholds=GRID):
    truth=np.asarray(truth,bool);gate=np.asarray(gate,bool);score=np.asarray(score,float)
    assert len(truth)==len(gate)==len(score) and np.isfinite(score).all()
    pos=np.sort(score[truth&gate]);neg=np.sort(score[~truth&gate])
    return dict(thresholds=thresholds.tolist(),positive=int(truth.sum()),normal=int((~truth).sum()),
        tp=(len(pos)-np.searchsorted(pos,thresholds,side="right")).tolist(),
        fp=(len(neg)-np.searchsorted(neg,thresholds,side="right")).tolist())

def evaluate(args):
    record=[]
    novel_detail=[]
    original=F.infer
    def capture(d,m,frozen,artifact,cut):
        p,g,s,old=original(d,m,frozen,artifact,cut)
        if args.seed not in F.CAL:
            record.append(sweep(d.attack.ne("normal")|d.fault.ne("none"),g,s))
            if F.kind_for(args.seed)!="known":
                for stratum,mask in (("standalone",d.attack.eq("normal")),("mixed",d.attack.ne("normal"))):
                    truth=d.fault.eq("report_freeze")&mask
                    def ep(eligible):
                        return F.S.episode_counts(d,truth,F.kind_for(args.seed),"fault_episode",eligible)
                    generic=ep(p.notice)
                    undetermined=ep(p.notice&F.V.V21.confirm(d,p.state.eq("undetermined")))
                    known=ep(p.notice&F.V.V21.confirm(d,p.loc[:,F.D.FAULTS].any(axis=1)))
                    attack=ep(p.notice&F.V.V21.confirm(d,p.loc[:,F.D.ATTACKS].any(axis=1)))
                    novel_detail.append(dict(stratum=stratum,total=generic["total"],detected=generic["detected"],
                        undetermined=undetermined["detected"],known_fault=known["detected"],attack_label=attack["detected"],
                        windows=int(truth.sum()),hit=int((truth&p.alarm).sum())))
        return p,g,s,old
    with patch.object(F,"infer",capture):
        F.world(args.seed,args.condition,args.raw,args.full,args.off,args.package,args.calibration,args.out)
    if args.seed not in F.CAL:
        path=args.out/"result.json"
        z=json.loads(path.read_text())
        assert len(record)==(2 if z["kind"]=="known" else 1)
        z["sweeps"]={"full":record[0]}
        if len(record)==2:z["sweeps"]["no_role"]=record[1]
        z["repetition"]=args.repetition
        z["novel_strata"]=novel_detail
        path.write_text(json.dumps(z,separators=(",",":")))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repetition",required=True,type=int,choices=REPETITIONS)
    p.add_argument("--mode",required=True,choices=("generate","prepare","evaluate","calibrate","aggregate"))
    p.add_argument("--seed",type=int)
    p.add_argument("--condition",choices=F.V.CONDITIONS)
    for k in ("raw","full","off","models","evidence","previous","calibration","package","input","out"):
        p.add_argument("--"+k,type=Path)
    a=p.parse_args()
    configure(a.repetition)
    if a.seed is not None:a.seed=mapped(a.repetition,a.seed)
    if a.mode=="generate":F.generate(a.seed,a.condition,a.out)
    elif a.mode=="prepare":F.prepare(a.seed,a.condition,a.raw,a.full,a.off,a.models,a.evidence,a.previous,a.calibration)
    elif a.mode=="evaluate":evaluate(a)
    elif a.mode=="calibrate":F.calibrate(a.input,a.out)
    else:
        F.aggregate(a.input,a.out)
        z=json.loads((a.out/"evaluation.json").read_text())
        assert all(w["repetition"]==a.repetition for w in z["worlds"])
        (a.out/"repetition.json").write_text(json.dumps(dict(repetition=a.repetition,cal=list(F.CAL),test=list(F.TEST),novel=F.NOVEL,model_hash=z["worlds"][0]["model_hash"],hours=4032,independent_hours=3744),indent=2))
if __name__=="__main__":main()
