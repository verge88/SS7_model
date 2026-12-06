"""Train and evaluate defensive SS7 incident classification on simulated KIE."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .network import OPS
from .simulator import CLASSES, FAULT_CLASSES, simulate

SPLITS = {
    "train": (70101, 70102, 70103),
    "validation": (70201, 70202),
    "test": (70501, 70502, 70503),
}
GROUPS = ("normal", "attack", "fault")
ROLES = ("SP", "STP", "SCP", "IGW")
FEATURES = (
    "kie_received", "kie_age", "kie_rtt", "zone_in",
    "reported_log_in", "reported_log_out", "reported_imbalance", "reported_drop",
    "reported_link_active_fraction", "reported_link_errors",
    "reported_proc_messages", "reported_proc_busy_ms", "reported_proc_queue_ms",
) + tuple(
    f"{metric}_{op}"
    for metric in ("reported_begin", "reported_complete", "reported_timeout",
                   "reported_share_in", "reported_share_out",
                   "peer_weighted", "peer_strength", "peer_support")
    for op in OPS
)
HISTORY = (
    "kie_received", "kie_rtt", "reported_log_in", "reported_log_out", "reported_drop",
    "reported_link_active_fraction", "reported_link_errors", "reported_proc_busy_ms",
    "reported_proc_queue_ms",
)
CONTEXT = tuple(
    f"{metric}_{op}"
    for metric in ("reported_in", "reported_out", "peer_signed", "peer_volume")
    for op in OPS
)
RATE_INPUTS = {
    "busy_per_message": ("reported_proc_busy_ms", "reported_proc_messages"),
    "queue_per_message": ("reported_proc_queue_ms", "reported_proc_messages"),
    "link_errors_per_message": ("reported_link_errors", "reported_log_out"),
    "drops_per_message": ("reported_drop", "reported_log_out"),
}
SHORT_HISTORY = (
    "reported_link_active_fraction", "reported_link_errors", "reported_log_in",
    "reported_log_out", "reported_drop", "kie_received", *RATE_INPUTS,
)


def segments(data):
    return (data["seed"].ne(data["seed"].shift()) |
            data["nid"].ne(data["nid"].shift()) |
            data["t"].ne(data["t"].shift() + 1)).cumsum()


def prepare(observations, enhanced=False):
    """Use only received counters, peer checks, KIE metadata and past windows."""
    data = observations.sort_values(["seed", "nid", "t"]).reset_index(drop=True)
    if data.duplicated(["seed", "nid", "t"]).any():
        raise ValueError("Duplicate observation for the same world, node and window")
    values = data.loc[:, FEATURES].copy()
    for role in ROLES:
        values[f"role_{role}"] = data["role"].eq(role).astype(float)
    segment = segments(data)
    previous = values.loc[:, HISTORY].groupby(segment).transform(
        lambda series: series.shift().rolling(10, min_periods=3).mean()
    )
    delta = (values.loc[:, HISTORY] - previous).add_suffix("_delta")
    values = pd.concat([values, delta], axis=1)
    if enhanced:
        rates = pd.DataFrame({
            name: np.log1p(np.expm1(values[numerator]) / np.expm1(values[denominator]).clip(lower=1))
            for name, (numerator, denominator) in RATE_INPUTS.items()
        }).where(values["kie_received"].eq(1), axis=0)
        values = pd.concat([values, data.reindex(columns=CONTEXT), rates], axis=1)
        short = values.loc[:, SHORT_HISTORY].groupby(segment).transform(
            lambda series: series.rolling(5, min_periods=2).mean()
        ).add_suffix("_mean5")
        values = pd.concat([values, short], axis=1)
    return data, values


def group_labels(labels):
    return np.select(
        [np.isin(labels, CLASSES), np.isin(labels, FAULT_CLASSES)],
        ["attack", "fault"], default="normal",
    )


def truth(data):
    return data["attack"].where(data["attack"].ne("normal"), data["fault"]).to_numpy()


def model(enhanced=False):
    return HistGradientBoostingClassifier(
        max_iter=140 if enhanced else 100, max_leaf_nodes=31,
        learning_rate=0.1, l2_regularization=1.0,
        class_weight="balanced", early_stopping=False, random_state=701,
    )


def group_scores(probabilities, classes, groups):
    categories = group_labels(classes)
    return np.column_stack([probabilities[:, categories == name].sum(axis=1) for name in groups])


def decisions(scores, thresholds, groups):
    passed = scores >= thresholds
    category = np.where(passed, scores, -1.0).argmax(axis=1)
    names = np.asarray(groups)
    return np.where(passed.any(axis=1), names[category], "normal")


def calibrate(scores, labels, groups):
    grid = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
    labels = labels if "fault" in groups else np.where(labels == "fault", "normal", labels)
    ranked = []
    for thresholds in np.array(np.meshgrid(*([grid] * len(groups)))).T.reshape(-1, len(groups)):
        predicted = decisions(scores, thresholds, groups)
        quality = f1_score(labels, predicted, labels=("normal", *groups), average="macro")
        ranked.append((quality, tuple(thresholds)))
    return np.asarray(max(ranked)[1])


def smoothed_probabilities(probabilities, segment, window):
    if window == 1:
        return probabilities
    return pd.DataFrame(probabilities).groupby(segment).transform(
        lambda series: series.rolling(window, min_periods=1).mean()
    ).to_numpy()


def alarm_metrics(actual, predicted, segment):
    normal = actual == "normal"
    attack = actual == "attack"
    fault = actual == "fault"
    alert = predicted != "normal"
    false = normal & alert
    # An alert starts after three consecutive abnormal outputs of the same kind.
    # Count it as false if all three are in a genuinely normal stretch.
    confirmed = np.zeros(len(predicted), dtype=bool)
    confirmed[2:] = (false[2:] & false[1:-1] & false[:-2] &
                     (predicted[2:] == predicted[1:-1]) &
                     (predicted[1:-1] == predicted[:-2]) &
                     (segment[2:] == segment[:-2]))
    confirmed[1:] &= ~confirmed[:-1] | (predicted[1:] != predicted[:-1]) | (segment[1:] != segment[:-1])
    return {
        "attack_recall": float((attack & (predicted == "attack")).sum() / max(attack.sum(), 1)),
        "fault_recall": float((fault & (predicted == "fault")).sum() / max(fault.sum(), 1)),
        "normal_alarm_rate": float(false.sum() / max(normal.sum(), 1)),
        "false_alert_fraction": float((alert & (predicted != actual)).sum() / max(alert.sum(), 1)),
        "false_alarm_starts": int(confirmed.sum()),
        "normal_windows": int(normal.sum()),
    }


def calibrate_enhanced(probabilities, classes, actual, segment, baseline, groups):
    """Choose precision and recall tradeoffs using validation worlds only."""
    grid = np.linspace(.20, .95, 16)
    thresholds_grid = np.array(np.meshgrid(grid, grid)).T.reshape(-1, 2)
    priorities = ("attack_recall", "fault_recall")
    costs = ("normal_alarm_rate", "false_alert_fraction")
    ranked = []
    for window in (1, 3, 5, 7):
        averaged = smoothed_probabilities(probabilities, segment, window)
        scores = group_scores(averaged, classes, groups)
        for thresholds in thresholds_grid:
            predicted = decisions(scores, thresholds, groups)
            metrics = alarm_metrics(actual, predicted, segment)
            gains = [metrics[key] - baseline[key] for key in priorities]
            reductions = [baseline[key] - metrics[key] for key in costs]
            # Scale the rate reduction to the baseline when comparing objectives.
            relative = [value / max(baseline[key], 1e-6) for key, value in zip(costs, reductions)]
            confirmed_gain = (baseline["false_alarm_starts"] - metrics["false_alarm_starts"]) / max(
                baseline["false_alarm_starts"], 1,
            )
            regressions = sum(min(value, 0.) for value in (*gains, *relative, confirmed_gain))
            fewer_episodes = metrics["false_alarm_starts"] <= baseline["false_alarm_starts"]
            both_improved = min(gains) > 0 and min(reductions) > 0 and fewer_episodes
            quality = (both_improved, regressions, min(gains), sum(gains), sum(relative), confirmed_gain, -window)
            ranked.append((quality, window, tuple(thresholds)))
    _, window, thresholds = max(ranked)
    return window, np.asarray(thresholds)


def classify(estimator, values, thresholds, groups, segment=None, window=1):
    probabilities = smoothed_probabilities(estimator.predict_proba(values), segment, window)
    categories = group_labels(estimator.classes_)
    scores = group_scores(probabilities, estimator.classes_, groups)
    selected = decisions(scores, thresholds, groups)
    subtype = np.full(len(values), "normal", dtype=object)
    for name in groups:
        matches = categories == name
        subtype[selected == name] = estimator.classes_[matches][
            probabilities[selected == name][:, matches].argmax(axis=1)
        ]
    return selected, subtype, scores


def evaluate(data, selected, subtype):
    actual = truth(data)
    actual_group = group_labels(actual)
    episode_results = {}
    for kind in (*CLASSES, *FAULT_CLASSES):
        matches = actual == kind
        subset = data.loc[matches, ["seed", "episode", "fault_episode", "t"]].copy()
        subset["correct"] = selected[matches] == group_labels([kind])[0]
        episode = "episode" if kind in CLASSES else "fault_episode"
        # A detected episode needs three consecutive correctly classified windows.
        detected = sum(
            bool((rows["correct"].rolling(3).sum() == 3).any())
            for _, rows in subset.groupby(["seed", episode], sort=False)
        )
        total = subset.groupby(["seed", episode]).ngroups
        episode_results[kind] = {
            "detected": detected, "total": total,
            "category_recall": float(np.mean(subset["correct"])) if matches.any() else None,
            "subtype_recall": float(np.mean(subtype[matches] == kind)) if matches.any() else None,
        }
    return {
        "window_metrics": classification_report(
            actual_group, selected, labels=GROUPS, zero_division=0, output_dict=True,
        ),
        "confusion_matrix": confusion_matrix(actual_group, selected, labels=GROUPS).tolist(),
        "episodes": episode_results,
        "alarms": alarm_metrics(actual_group, selected, segments(data).to_numpy()),
    }


def benchmark(output, hours, profile):
    output.mkdir(parents=True, exist_ok=True)
    worlds = {}
    for split, seeds in SPLITS.items():
        frames = []
        for seed in seeds:
            print(f"{split} world {seed}", flush=True)
            data, _, _ = simulate(
                seed, hours=hours, profile=profile, replay=True,
                technical_faults=True, benign_processor_noise=True,
            )
            frames.append(data)
        worlds[split] = pd.concat(frames, ignore_index=True)
    prior = {split: prepare(frame) for split, frame in worlds.items()}
    improved = {split: prepare(frame, enhanced=True) for split, frame in worlds.items()}
    train, x_train = prior["train"]
    validation, x_validation = prior["validation"]
    test, x_test = prior["test"]
    training_labels = truth(train)
    validation_groups = group_labels(truth(validation))
    report = {"class_order": GROUPS, "seeds": SPLITS, "hours": hours, "profile": profile}
    for name, groups in (("attack_only", ("attack",)), ("baseline_joint", ("attack", "fault"))):
        print(f"Fitting {name}", flush=True)
        labels = (training_labels if "fault" in groups
                  else np.where(np.isin(training_labels, CLASSES), training_labels, "normal"))
        estimator = model().fit(x_train, labels)
        scores = group_scores(estimator.predict_proba(x_validation), estimator.classes_, groups)
        thresholds = calibrate(scores, validation_groups, groups)
        selected, subtype, _ = classify(estimator, x_test, thresholds, groups)
        report[name] = evaluate(test, selected, subtype)
        report[name]["thresholds"] = dict(zip(groups, thresholds.tolist()))
    # The joint baseline is the previous recipe, retrained and tested on the same inputs.
    validation_segment = segments(validation).to_numpy()
    test_segment = segments(test).to_numpy()
    baseline_validation = alarm_metrics(
        validation_groups, decisions(scores, thresholds, groups), validation_segment,
    )
    print("Fitting joint with causal context", flush=True)
    enhanced = model(enhanced=True).fit(improved["train"][1], training_labels)
    validation_probabilities = enhanced.predict_proba(improved["validation"][1])
    window, thresholds = calibrate_enhanced(
        validation_probabilities, enhanced.classes_, validation_groups,
        validation_segment, baseline_validation, groups,
    )
    selected, subtype, _ = classify(
        enhanced, improved["test"][1], thresholds, groups, test_segment, window,
    )
    report["joint"] = evaluate(test, selected, subtype)
    report["joint"]["thresholds"] = dict(zip(groups, thresholds.tolist()))
    report["joint"]["score_window"] = window
    report["validation_baseline"] = baseline_validation
    validation_selected, _, _ = classify(
        enhanced, improved["validation"][1], thresholds, groups, validation_segment, window,
    )
    report["validation_joint"] = alarm_metrics(
        validation_groups, validation_selected, validation_segment,
    )
    joblib.dump({"estimator": enhanced, "thresholds": thresholds, "groups": groups,
                 "enhanced": True, "score_window": window},
                output / "incident_model.joblib", compress=3)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def predict(observations, model_path, output):
    bundle = joblib.load(model_path)
    data, values = prepare(pd.read_pickle(observations), enhanced=bundle.get("enhanced", False))
    group, subtype, scores = classify(
        bundle["estimator"], values, bundle["thresholds"], bundle["groups"],
        segments(data).to_numpy(), bundle.get("score_window", 1),
    )
    result = data.loc[:, ["seed", "nid", "t", "role"]].copy()
    result["category"] = group
    result["subtype"] = subtype
    for name, score in zip(bundle["groups"], scores.T):
        result[f"{name}_score"] = score
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("benchmark", help="Train, calibrate and evaluate on separate worlds")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--hours", type=int, default=6)
    train.add_argument("--profile", choices=("legacy", "moderate", "busy", "peak"), default="legacy")
    infer = commands.add_parser("predict", help="Classify observations from a trusted pickle")
    infer.add_argument("--input", type=Path, required=True)
    infer.add_argument("--model", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "benchmark":
        benchmark(args.output, args.hours, args.profile)
    else:
        predict(args.input, args.model, args.output)


if __name__ == "__main__":
    main()
