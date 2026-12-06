"""Batch inference from a chronological V37 observation stream without ground truth."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import v37_diagnosis as diagnosis
from . import v37_diagnosis_study as study
from . import v37_operating_point as operating
from . import v37_tail as v37


def predict(observations, frozen, artifact):
    bundle = artifact["diagnosis"]
    if bundle["hashes"] != frozen.hashes or bundle["gate_params"] != frozen.params:
        raise ValueError("Diagnosis requires the V37 weights and working point used for training")
    required = list(dict.fromkeys([*diagnosis.KEYS, *frozen.columns, "policy_warning", "report_warning",
                                   *("baseline_" + h for h in diagnosis.ATTACKS)]))
    missing = sorted(set(required).difference(observations))
    if missing:
        raise ValueError("Missing V37 observations: " + ", ".join(missing))
    frame = observations.loc[:, required].reset_index(drop=True)
    keys = frame[diagnosis.KEYS]
    if keys.isna().any().any() or keys.duplicated().any() or not keys.equals(keys.sort_values(diagnosis.KEYS)):
        raise ValueError("Provide unique observations in seed, node, timestamp order")
    if frame.empty:
        raise ValueError("No observations supplied")
    x = frame[frozen.columns].to_numpy(np.float32)
    gate, _ = v37.cascade_alarm(frame, x, frozen.models[37], {}, {}, frozen.models[34],
                                {}, {"180": frozen.models[31]}, frozen.params)
    intermediate = diagnosis.decide(frame, gate, diagnosis.evidence(frame, bundle["model"]), bundle["cuts"])
    result = operating.apply(frame, intermediate, artifact["policy"], artifact["ranker"], artifact["cut"])
    return pd.concat([keys, result], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Prepared fusion.pkl or observations-only pickle")
    parser.add_argument("--models", type=Path, required=True, help="FrozenTrial model directories")
    parser.add_argument("--detector", type=Path, required=True, help="Calibrated incident-detector.joblib")
    parser.add_argument("--out", type=Path, required=True, help="Destination CSV")
    args = parser.parse_args()
    result = predict(pd.read_pickle(args.input), study.FrozenTrial(args.models), joblib.load(args.detector))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
