"""Frozen dissertation attack detector with V37 technical diagnosis on the same SS7 observations."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import detectors as original
from . import ml_baseline_benchmark as benchmark
from . import rolecut_development as rolecuts
from . import v37_diagnosis as diagnosis
from . import v37_diagnosis_study as study
from . import v37_tail as v37


def thesis_margins(frame, model, cuts):
    """Apply the archived multiclass HGB, fresh-report specialists and per-role cuts."""
    x = model["im"].transform(benchmark.array(frame, model["cols"])).astype(np.float32, copy=False)
    estimators = model["est"]
    base = estimators["HGB + KIE"]
    if list(base.classes_) != list(range(len(benchmark.LABELS))):
        raise ValueError("Unexpected archived attack classifier classes")
    probabilities = base.predict_proba(x)
    scores = {h: probabilities[:, i] for i, h in enumerate(benchmark.LABELS) if i}
    specialist = np.zeros(len(frame))
    fresh = frame.kie_received.eq(1) & frame.kie_age.eq(0)
    for role in rolecuts.ROLES:
        ix = np.flatnonzero(fresh & frame.role.eq(role))
        if len(ix):
            specialist[ix] = estimators["role_" + role].predict_proba(x[np.ix_(ix, model["ki"])])[:, 1]
    scores["compromise_behavior"] = specialist
    return rolecuts.collapse(frame, scores, cuts, ("compromise_behavior",))[0]


def combine(frame, margins, technical):
    """Independent confirmation streams with the original attack timestamp and winning head."""
    if not frame.index.equals(technical.index) or frame.seed.nunique() != 1:
        raise ValueError("Pass aligned observations from one realization")
    out = frame[diagnosis.KEYS].copy()
    out["attack_alarm"] = np.maximum.reduce(list(margins.values())) > 0
    attack_heads = np.full(len(out), "", dtype=object)
    for i, head in original.alarms(frame, margins):
        attack_heads[i] = head
    out["attack_notice_head"] = attack_heads
    out["attack_notice"] = attack_heads != ""
    for h in diagnosis.ATTACKS:
        out[h] = margins[h] > 0
    out["compromise"] |= margins["compromise_behavior"] > 0
    fault_eligible = np.zeros(len(out), bool)
    for h in diagnosis.FAULTS:
        raw = technical[h].to_numpy(bool)
        # A rescue has already met three consecutive same-family observations.
        eligible = v37.V21.confirm(frame, raw) | (raw & technical.technical_rescue)
        out[h] = raw
        out["confirmed_" + h] = eligible
        fault_eligible |= eligible
    out["fault_alarm"] = out.loc[:, diagnosis.FAULTS].any(axis=1)
    out["fault_notice"] = v37.V21.notify(frame, fault_eligible)
    out["alarm"] = out.attack_alarm | out.fault_alarm
    out["notice"] = out.attack_notice | out.fault_notice
    out["state"] = np.select([out.attack_alarm & out.fault_alarm, out.attack_alarm, out.fault_alarm],
                             ["mixed", "attack", "technical_fault"], "normal")
    return out


def evaluate(raw, prepared, prediction, seed, condition, repetition, manifest):
    normal = prepared.attack.eq("normal") & prepared.fault.eq("none")
    rows = []
    for h in (*diagnosis.ATTACKS, *diagnosis.FAULTS):
        attack = h in diagnosis.ATTACKS
        truth = prepared.attack.eq(h) if attack else prepared.fault.eq(h)
        key = "episode" if attack else "fault_episode"
        head = prediction.attack_notice_head.replace({"compromise_behavior": "compromise"})
        typed = head.eq(h) if attack else prediction["confirmed_" + h] & prediction.fault_notice
        for arm, notices in (("thesis", prediction.attack_notice), ("combined", prediction.notice),
                             ("typed", typed)):
            rows.append(dict(arm=arm, **study.episode_counts(prepared, truth, h, key, notices)))
    return dict(seed=seed, condition=condition, repetition=repetition, wire=manifest["wire"],
                historical=study.counts(~normal, prediction.attack_alarm),
                combined=study.counts(~normal, prediction.alarm),
                technical=study.counts(prepared.fault.ne("none"), prediction.fault_alarm),
                historical_normal_notices=int((prediction.attack_notice & normal).sum()),
                combined_normal_notices=int((prediction.notice & normal).sum()),
                lost_attack_alarms=int((prediction.attack_alarm & ~prediction.alarm).sum()),
                lost_attack_notices=int((prediction.attack_notice & ~prediction.notice).sum()),
                original_attack_notices=int(prediction.attack_notice.sum()), episodes=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=v37.TEST)
    parser.add_argument("--condition", required=True, choices=v37.CONDITIONS)
    parser.add_argument("--repetition", type=int, required=True, choices=range(1, 11))
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root, seed, cond = args.root, args.seed, args.condition
    path = root / "raw"
    v37.world(seed, cond, path)
    raw = pd.read_pickle(path / "data.pkl").sort_values(diagnosis.KEYS).reset_index(drop=True)
    frozen = study.FrozenTrial(root / "models")
    d, gate, manifest = frozen.read(root / "worlds", seed, cond)
    fields = [*diagnosis.KEYS, "role", "episode", "attack", "fault_episode", "fault"]
    pd.testing.assert_frame_equal(raw[fields], d[fields])
    for name in ("kie_received", "kie_age", "reported_proc_queue_ms"):
        np.testing.assert_array_equal(raw[name].to_numpy(), d["obs_" + name].to_numpy())
    transport = study.read_json(path / "transport.json")
    assert transport["background_digest"] == manifest["background_digest"]
    assert transport["kie_wire_bytes"] == manifest["wire"]["kie_bytes"]
    assert transport["probe_wire_bytes"] == manifest["wire"]["probe_bytes"]
    bundle = joblib.load(root / "diagnosis" / "diagnosis.joblib")
    assert bundle["hashes"] == frozen.hashes and bundle["gate_params"] == frozen.params
    technical = diagnosis.decide(d, gate, diagnosis.evidence(d, bundle["model"]), bundle["cuts"])
    historic = joblib.load(root / "historic-model" / "models.joblib")
    selection = study.read_json(root / "historic-cuts" / "selection.json")
    if selection["run"] != args.repetition:
        raise ValueError("Historical model and thresholds must use the same repetition")
    margins = thesis_margins(raw, historic, selection["cuts"]["Hybrid HGB-KIE"])
    result = combine(raw, margins, technical)
    native = original.alarms(raw, margins)
    observed = [(i, result.attack_notice_head.iat[i]) for i in np.flatnonzero(result.attack_notice)]
    if native != observed:
        raise ValueError("Changed attack notification timestamps or head attribution")
    report = evaluate(raw, d, result, seed, cond, args.repetition, manifest)
    assert report["lost_attack_alarms"] == report["lost_attack_notices"] == 0
    out = root / "results"
    out.mkdir(exist_ok=True)
    (out / "result.json").write_text(json.dumps(report, indent=2))
    print("PAIR", seed, cond, json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
