"""Incident attribution and persistent technical evidence for a frozen V37 detector."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import hybrid_incidents as hybrid
from . import operational_validation as operational

FAULTS = (*hybrid.CAUSES, "report_freeze", "service_config_fault")
ATTACKS = hybrid.V3.ATTACKS
KEYS = ["seed", "nid", "t"]
# These are observations available in existing V37 prepared frames.
FEATURES = tuple("score_" + head for head in hybrid.HEADS) + (
    "score_report", "score_exposure", "obs_kie_received", "obs_kie_age",
    "obs_health_edge_down_fraction", "obs_health_edge_coverage",
    "obs_health_count_gap", "obs_health_worker_recent_failure",
    "obs_health_route_recent_mismatch", "obs_health_mem_recent_reject",
    "obs_life_overdue120_mean5", "obs_policy_state", "obs_policy_observed",
    "obs_policy_mismatch", "obs_policy_authorized_disabled",
) + tuple("role_" + role for role in hybrid.ROLES)


def fit(rows):
    if set(rows.fault) != {"none", *FAULTS}:
        raise ValueError("Missing or unexpected technical class in training")
    classifier = HistGradientBoostingClassifier(
        max_iter=90, learning_rate=.09, max_leaf_nodes=15, min_samples_leaf=30,
        l2_regularization=3, early_stopping=False, random_state=126001)
    return classifier.fit(rows.loc[:, FEATURES], rows.fault)


def evidence(frame, classifier):
    proba = pd.DataFrame(classifier.predict_proba(frame.loc[:, FEATURES]),
                         columns=classifier.classes_, index=frame.index)
    # Technical families are mutually exclusive in this simulator. An attack
    # can coexist with any family and never competes for this probability mass.
    return proba.loc[:, FAULTS]


def sustained_scores(frame, scores):
    """Minimum score across three adjacent observations of the same node."""
    valid = operational.confirm(frame[KEYS], np.ones(len(frame), dtype=bool))
    rolling = scores.rolling(3, min_periods=3).min()
    rolling.loc[~valid, :] = -np.inf
    return rolling


def calibrate(frames):
    # The input is a list of (truth frame, V37 alarm, probabilities), each
    # sorted world kept separate, so no temporal state crosses realizations.
    cuts = {}
    grid = (.05, .1, .2, .35, .5, .65, .8, .9, .97)
    pooled = pd.concat([frame.fault for frame, _, _ in frames]).to_numpy()
    scores = pd.concat([p for _, _, p in frames], ignore_index=True)
    persistent = [(f.attack.eq("normal") & f.fault.eq("none") & ~gate,
                   sustained_scores(f, p)) for f, gate, p in frames]
    winners = scores.idxmax(axis=1).to_numpy()
    for cause in FAULTS:
        truth = pooled == cause
        if not truth.any():
            raise ValueError("Missing calibration positives for " + cause)
        values = scores[cause].to_numpy()
        def f1(cut):
            pred = (winners == cause) & (values > cut)
            return 2 * np.count_nonzero(truth & pred) / (truth.sum() + pred.sum())
        typed = max(grid, key=lambda cut: (f1(cut), cut))
        # Strict comparison at inference. The maximum excludes every added
        # normal-window alarm observed on calibration, including tied scores.
        peaks = [float(p.loc[m, cause].max()) for m, p in persistent if m.any()]
        rescue = max([typed, *peaks])
        cuts[cause] = {"typed": float(typed), "rescue": float(rescue)}
    return cuts


def decide(frame, gate, probabilities, cuts):
    """Inference accepts observations, calibrated scores and the frozen alarm."""
    gate = np.asarray(gate, dtype=bool)
    if gate.shape != (len(frame),) or not probabilities.index.equals(frame.index):
        raise ValueError("Alarm and diagnostic scores must align with observations")
    if tuple(probabilities.columns) != FAULTS or not np.isfinite(probabilities).all().all():
        raise ValueError("Invalid technical probabilities")
    winner = probabilities.idxmax(axis=1)
    typed = pd.DataFrame({h: winner.eq(h) & probabilities[h].gt(cuts[h]["typed"])
                          for h in FAULTS}, index=frame.index)
    sustained = sustained_scores(frame, probabilities.where(typed, 0.0))
    confirmed = pd.DataFrame({h: sustained[h].gt(cuts[h]["rescue"]) for h in FAULTS})
    rescue = ~gate & confirmed.any(axis=1).to_numpy()
    alarm = gate | rescue
    out = pd.DataFrame({"v37_alarm": gate, "alarm": alarm, "technical_rescue": rescue},
                       index=frame.index)
    for h in ATTACKS:
        out[h] = gate & frame["baseline_" + h].to_numpy(bool)
    for h in FAULTS:
        out[h] = alarm & typed[h]
    attack = out.loc[:, ATTACKS].any(axis=1)
    fault = out.loc[:, FAULTS].any(axis=1)
    out["state"] = np.select([attack & fault, attack, fault, alarm],
                             ["mixed", "attack", "technical_fault", "undetermined"], "normal")
    # Keep the original notification timeline. A prior technical notification
    # must never consume the cooldown of the original attack-capable detector.
    out["v37_notice"] = operational.notify(frame, operational.confirm(frame, gate))
    out["rescue_notice"] = operational.notify(frame, rescue)
    out["notice"] = out.v37_notice | out.rescue_notice
    return out
