"""Select a V37 incident operating point on CAL and evaluate frozen policy on CERT."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import v37_diagnosis as diagnosis
from . import v37_diagnosis_study as study
from . import v37_tail as v37

TARGET_FPR = .000098
# Number of preceding alarm windows in a bounded history, with independent
# observable support that may admit an attack/technical alarm immediately.
OPTIONS = [(0, 0, "none")] + [(w, hits, keep) for w, hits in ((1,1),(3,1),(3,2),(4,3),(5,4))
                               for keep in ("none","compromise","attack","audit")]


def recent(frame, alarms, window):
    keys = frame[diagnosis.KEYS]
    boundary = keys.seed.ne(keys.seed.shift()) | keys.nid.ne(keys.nid.shift()) | keys.t.diff().ne(1)
    groups = boundary.cumsum()
    history = pd.Series(alarms, index=frame.index).groupby(groups, sort=False).shift()
    return history.groupby(groups, sort=False).transform(
        lambda s: s.rolling(window, min_periods=1).sum()).fillna(0).to_numpy()


def accepted(frame, result, policy, histories=None):
    w, hits, keep = policy
    gate = result.alarm.to_numpy(bool)
    if not w:
        return gate.copy()
    prior = recent(frame, gate, w) if histories is None else histories[w]
    evidence = prior >= hits
    if keep == "compromise":
        evidence |= frame.baseline_compromise.to_numpy(bool)
    elif keep == "attack":
        evidence |= result.loc[:, diagnosis.ATTACKS].any(axis=1).to_numpy()
    elif keep == "audit":
        evidence |= frame.policy_warning.to_numpy(bool) | frame.report_warning.to_numpy(bool)
    return gate & evidence


def apply(frame, result, policy):
    """Output one raw alarm per window and one independent shared cooldown per node."""
    alarm = accepted(frame, result, policy)
    out = result.loc[:, (*diagnosis.ATTACKS, *diagnosis.FAULTS)].multiply(alarm, axis=0).astype(bool)
    out["alarm"] = alarm
    out["notice"] = v37.V21.notify(frame, v37.V21.confirm(frame, alarm))
    attack = out.loc[:, diagnosis.ATTACKS].any(axis=1)
    fault = out.loc[:, diagnosis.FAULTS].any(axis=1)
    out["state"] = np.select([attack & fault, attack, fault, alarm],
                             ["mixed","attack","technical_fault","undetermined"], "normal")
    return out


def criterion(metrics):
    # Rank by the weakest condition for detected compromise, then overall
    # attack episodes, then fault-window recall. No use of CERT or old TEST.
    def worst(num, den):
        return min(row[num] / row[den] for row in metrics.values())
    return (worst("compromise_hit","compromise_total"), worst("attack_hit","attack_total"),
            worst("fault_tp","fault_total"), -sum(row["fp"] for row in metrics.values()))


def measures(d, alarm, notice):
    a = d.attack.ne("normal")
    f = d.fault.ne("none")
    positive = a | f
    c = study.counts(positive, alarm)
    c.update(normal=int((~positive).sum()), fault_total=int(f.sum()), fault_tp=int((f & alarm).sum()),
             normal_notices=int((~positive & notice).sum()))
    for label, mask in (("attack",a), ("compromise",d.attack.eq("compromise")), ("fault",f)):
        # Episode identifiers may repeat across families, so calculate per family.
        column, key = ("fault", "fault_episode") if label == "fault" else ("attack","episode")
        # For a notice to count, all 3 adjacent supporting windows must be
        # inside the same episode on the same node. State is not reset at onset.
        valid = v37.V21.confirm(d, mask) & d[key].eq(d[key].shift()) & d[key].eq(d[key].shift(2))
        valid &= d[column].eq(d[column].shift()) & d[column].eq(d[column].shift(2))
        q = d.loc[mask, ["nid",column,key]].copy()
        q["hit"] = (valid & notice)[mask]
        detected = q.groupby(["nid",column,key], sort=False).hit.any()
        c[label+"_hit"] = int(detected.sum())
        c[label+"_total"] = len(detected)
    return c


def sum_rows(rows):
    return {key: sum(r[key] for r in rows) for key in rows[0]}


def read(root, frozen, bundle, seed):
    cond = v37.condition_for(seed)
    d, gate, _ = frozen.read(root, seed, cond)
    result = diagnosis.decide(d, gate, diagnosis.evidence(d, bundle["model"]), bundle["cuts"])
    return cond, d, result


def select(root, frozen, bundle):
    rows = {p: {k: [] for k in v37.CONDITIONS} for p in OPTIONS}
    for seed in study.CAL:
        cond, d, result = read(root, frozen, bundle, seed)
        histories = {w: recent(d, result.alarm, w) for w in set(p[0] for p in OPTIONS) if w}
        for p in OPTIONS:
            al = accepted(d, result, p, histories)
            notice = v37.V21.notify(d, v37.V21.confirm(d, al))
            rows[p][cond].append(measures(d, al, notice))
    pooled = {p: {c: sum_rows(rr) for c,rr in conditions.items()} for p,conditions in rows.items()}
    feasible = [p for p,conditions in pooled.items() if all(
        r["fp"] / r["normal"] <= TARGET_FPR for r in conditions.values())]
    if not feasible:
        raise ValueError("No operating point meets the prespecified CAL FPR in both conditions")
    selected = max(feasible, key=lambda p: criterion(pooled[p]))
    return selected, [{"policy":p,"counts":pooled[p],"eligible":p in feasible} for p in OPTIONS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root
    frozen = study.FrozenTrial(root / "models")
    bundle = joblib.load(root / "diagnosis" / "diagnosis.joblib")
    assert frozen.hashes == bundle["hashes"] and frozen.params == bundle["gate_params"]
    assert not set(v37.CERT) & set((*bundle["train"], *bundle["calibration"], *v37.TEST))
    policy, calibration = select(root / "worlds", frozen, bundle)
    out = root / "results"
    out.mkdir(exist_ok=True)
    (out / "operating_point.json").write_text(json.dumps(dict(policy=policy, target=TARGET_FPR,
        train=bundle["train"], cal=study.CAL, cert=v37.CERT, calibration=calibration), indent=2))
    print("LOCKED", policy, flush=True)
    rows = []
    for seed in v37.CERT:
        cond, d, res = read(root / "worlds", frozen, bundle, seed)
        pred = apply(d, res, policy)
        typed = []
        for h in (*diagnosis.ATTACKS,*diagnosis.FAULTS):
            is_attack = h in diagnosis.ATTACKS
            mask = d.attack.eq(h) if is_attack else d.fault.eq(h)
            matched = pred.notice & v37.V21.confirm(d,pred[h])
            typed.append(study.episode_counts(d,mask,h,"episode" if is_attack else "fault_episode",matched))
        baseline = measures(d, res.alarm, res.notice)
        current = measures(d, pred.alarm, pred.notice)
        rows.append(dict(seed=seed,condition=cond,baseline=baseline,selected=current,typed=typed))
    summary = {}
    for c in v37.CONDITIONS:
        subset = [r for r in rows if r["condition"] == c]
        v = {k: sum_rows([r[k] for r in subset]) for k in ("baseline","selected")}
        v["typed"] = {h: {key:sum(e[key] for row in subset for e in row["typed"] if e["cause"] == h)
                             for key in ("detected","total")} for h in (*diagnosis.ATTACKS,*diagnosis.FAULTS)}
        summary[c] = v
        print("CERTIFIED_SET", c, json.dumps(v), flush=True)
    (out / "evaluation.json").write_text(json.dumps(dict(summary=summary, worlds=rows),indent=2))


if __name__ == "__main__":
    main()
