"""Replay the archived V37 robust/450 trial on paired SS7 worlds."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import v37_tail as v37
from . import v37_diagnosis as diagnosis

TRAIN = tuple(seed for seed in v37.CAL if v37.index(seed) % 12 < 6)
CAL = tuple(seed for seed in v37.CAL if seed not in TRAIN)
ARM = "robust_450_cal_trial"


def read_json(path):
    return json.loads(path.read_text())


class FrozenTrial:
    def __init__(self, root):
        calibration = read_json(root / "v37-calibration" / "calibration.json")
        self.params = calibration["selected"]["robust"]["450"]["trial"]["params"]
        if (self.params["stage"], self.params["rescue"], self.params["veto"]) != (180, "mine2", "old"):
            raise ValueError("Unexpected frozen V37 trial")
        self.models = {}
        self.hashes = {}
        self.columns = None
        for version in (31, 34, 37):
            path = root / f"v{version}-model-180"
            meta = read_json(path / "training.json")
            model_path = path / "model.joblib"
            digest = v37.V9.sha(model_path)
            if meta["model_hash"] != digest or meta["capacity"] != 180:
                raise ValueError("Frozen weights differ from training manifest")
            self.hashes[str(version)] = digest
            model = joblib.load(model_path)
            if self.columns is None:
                self.columns = meta["columns"]
                self.source = (meta["hashes"], meta["v20_calibration_hash"])
            if (self.columns != meta["columns"] or model["columns"] != self.columns or
                    self.source != (meta["hashes"], meta["v20_calibration_hash"])):
                raise ValueError("Incompatible frozen feature or observer manifest")
            self.models[version] = model
        if calibration["model_hashes"]["180"] != self.hashes["37"]:
            raise ValueError("Calibration does not match the V37 model")

    def read(self, root, seed, condition):
        path = root / f"v37-{v37.split(seed)}-{seed}-{condition}"
        d, m = v37.load(path, seed, condition)
        if self.columns != m["columns"] or self.source != (m["hashes"], m["calibration_hash"]):
            raise ValueError("World and frozen weights use different features or observers")
        x = d[self.columns].to_numpy(np.float32)
        gate, _ = v37.cascade_alarm(d, x, self.models[37], {}, {}, self.models[34],
                                    {}, {"180": self.models[31]}, self.params)
        return d, gate, m


def train(root, frozen):
    samples = []
    for seed, cond in v37.specs(TRAIN):
        d, gate, _ = frozen.read(root, seed, cond)
        abnormal = d.attack.ne("normal") | d.fault.ne("none")
        keep = abnormal | gate
        ordinary = d.index[~keep]
        rng = np.random.default_rng(seed)
        keep.loc[rng.choice(ordinary, min(2500, len(ordinary)), replace=False)] = True
        samples.append(d.loc[keep, [*diagnosis.FEATURES, "fault"]])
    return diagnosis.fit(pd.concat(samples, ignore_index=True))


def calibrate(root, frozen, model):
    frames = []
    for seed, cond in v37.specs(CAL):
        d, gate, _ = frozen.read(root, seed, cond)
        frames.append((d[[*diagnosis.KEYS, "attack", "fault"]].copy(), gate,
                       diagnosis.evidence(d, model)))
    return diagnosis.calibrate(frames)


def counts(truth, pred):
    return {"tp": int((truth & pred).sum()), "fp": int((~truth & pred).sum()),
            "fn": int((truth & ~pred).sum()), "tn": int((~truth & ~pred).sum())}


def episode_counts(d, y, kind, id_col, notices):
    # All three supporting timestamps and the notification must fall inside
    # the same labeled episode on the same node. Never use truth at inference.
    ids = d[id_col]
    same = ids.eq(ids.shift(1)) & ids.eq(ids.shift(2))
    match = v37.V21.confirm(d, y) & same & notices
    subset = d.loc[y, ["seed", "nid", id_col]].copy()
    subset["hit"] = np.asarray(match)[y]
    episodes = subset.groupby(["seed", "nid", id_col], sort=False).hit.any()
    return {"cause": kind, "detected": int(episodes.sum()), "total": len(episodes)}


def evaluate(d, result, manifest, archive):
    normal = d.attack.eq("normal") & d.fault.eq("none")
    positive = ~normal
    original = counts(positive, result.v37_alarm)
    if (original["tp"], original["fp"]) != (archive["tp"], archive["fp"]):
        raise ValueError("Replayed V37 predictions disagree with archived counts")
    if (result.v37_alarm & ~result.alarm).any() or (result.v37_notice & ~result.notice).any():
        raise ValueError("Lost an original alarm or notification")
    rows = []
    episodes = []
    for h in (*diagnosis.ATTACKS, *diagnosis.FAULTS):
        attack = h in diagnosis.ATTACKS
        truth = d.attack.eq(h) if attack else d.fault.eq(h)
        rows.append({"cause": h, **counts(truth, result[h])})
        key = "episode" if attack else "fault_episode"
        typed = result.v37_notice & v37.V21.confirm(d, result.v37_alarm & result[h])
        if not attack:
            typed |= result.rescue_notice & result[h]
        for name, notices in (("v37_any", result.v37_notice),
                              ("extended_any", result.notice), ("extended_typed", typed)):
            episodes.append({"arm": name, **episode_counts(d, truth, h, key, notices)})
    fault = d.fault.ne("none")
    attack = d.attack.ne("normal")
    mixed = attack & fault
    typed_fault = result.loc[:, diagnosis.FAULTS].any(axis=1)
    typed_attack = result.loc[:, diagnosis.ATTACKS].any(axis=1)
    correct_attack = np.logical_or.reduce([d.attack.eq(h) & result[h] for h in diagnosis.ATTACKS])
    correct_fault = np.logical_or.reduce([d.fault.eq(h) & result[h] for h in diagnosis.FAULTS])
    return {"v37": original, "extended": counts(positive, result.alarm),
            "lost_v37_alerts": int((result.v37_alarm & ~result.alarm).sum()),
            "lost_v37_notices": int((result.v37_notice & ~result.notice).sum()),
            "normal_windows": int(normal.sum()), "v37_normal_notices": int((normal & result.v37_notice).sum()),
            "extended_normal_notices": int((normal & result.notice).sum()),
            "pure_attack_as_fault": int((attack & ~fault & typed_fault).sum()),
            "pure_attack_windows": int((attack & ~fault).sum()),
            "pure_fault_as_attack": int((fault & ~attack & typed_attack).sum()),
            "pure_fault_windows": int((fault & ~attack).sum()),
            "mixed_both_correct": int((mixed & correct_attack & correct_fault).sum()),
            "mixed_windows": int(mixed.sum()), "undetermined": int(result.state.eq("undetermined").sum()),
            "any_fault": counts(fault, typed_fault), "typed": rows, "episodes": episodes,
            "wire": manifest["wire"], "seed": manifest["seed"], "condition": manifest["condition"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = FrozenTrial(args.models)
    model = train(args.worlds, frozen)
    cuts = calibrate(args.worlds, frozen, model)
    bundle = dict(model=model, cuts=cuts, features=diagnosis.FEATURES, train=TRAIN, calibration=CAL,
                  hashes=frozen.hashes, gate_params=frozen.params, reference_arm=ARM)
    joblib.dump(bundle, args.out / "diagnosis.joblib", compress=3)
    print("Frozen before TEST", TRAIN, CAL, cuts, flush=True)
    all_rows = []
    for seed in v37.TEST:
        for cond in v37.CONDITIONS:
            d, gate, manifest = frozen.read(args.worlds, seed, cond)
            result = diagnosis.decide(d, gate, diagnosis.evidence(d, model), cuts)
            archive = read_json(args.reference / f"v37-result-{seed}-{cond}" / "summary.json")
            if (archive["seed"], archive["condition"]) != (seed, cond):
                raise ValueError("Unexpected archived reference world")
            row = evaluate(d, result, manifest, archive["arms"][ARM])
            all_rows.append(row)
            print("TEST", seed, cond, row["v37"], row["extended"], flush=True)
    (args.out / "worlds.json").write_text(json.dumps(all_rows, indent=2))
    for cond in v37.CONDITIONS:
        rows = [r for r in all_rows if r["condition"] == cond]
        for field in ("v37", "extended", "any_fault"):
            total = {k: sum(row[field][k] for row in rows) for k in rows[0][field]}
            print("TOTAL", cond, field, json.dumps(total), flush=True)
        for field in ("episodes", "typed"):
            keys = ["arm", "cause"] if field == "episodes" else ["cause"]
            table = pd.DataFrame([item for row in rows for item in row[field]]).groupby(keys).sum()
            table.to_csv(args.out / f"{cond}-{field}.csv")
            print(cond, field, table.to_string(), flush=True)
        other = {k: sum(r[k] for r in rows) for k in rows[0] if isinstance(rows[0][k], int) and k != "seed"}
        print("DETAIL", cond, json.dumps(other), flush=True)


if __name__ == "__main__":
    main()
