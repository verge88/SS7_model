# v0.42 — independent observation and adjacent KIE summaries

Targeted screening experiment following v0.41. Five repetitions, four new
TRAIN and four CAL worlds per repeat, three paired test conditions:
nominal, zero additional processing, weak plus benign background.
Seeds 87001–87705 and 89001–89005, disjoint from prior tests. 55 new
24-hour simulations, 1320 modeled hours, 280 episodes per condition.
Reuse frozen v0.38/v0.39 conventional channels and the empirical
holding-time fit. No new attack mechanisms or changes to the workload.

All observations include existing stage counters. Three new specialists
receive identical TRAIN rows, weighting, HGB settings and TRAIN-only
imputation. Matched KIE uses ordinary network plus stage features.
Adjacent KIE adds summaries of actual fresh neighboring KIE reports
using the existing edge_context observation function (no added report
fields). Independent Observation also adds noisy passive link monitor
volume/share summaries and existing tap discrepancies, with past-only
rolling deviations. The latter is a privileged *explicit* observation
arm: it assumes synchronized, trustworthy, independent passive sensors
cover monitored nodes' incident links and their observations reach the
coordinator. The existing simulated tap measures successful abstract
hops with 1.2% miss and 0.5% extra per count; no episode metadata or
hidden simulator state is provided as a model feature. This is not
integrity attestation, real packet decoding, or verification of actual
operator instrumentation. Sensor transfer overhead, sensor compromise,
coverage loss and synchronization errors are not modeled. No claim
that extra observations are available through existing KIE alone.

All three scores fused with the frozen corroborated channel. Fourth
control: Corroborated Recalibrated, no new specialist. All arms use
the same CAL worlds, 8/1 calibration budgets, 20/2 operational limits,
three-window confirmation and twenty-window cooldown. Test labels
are used only for evaluation. Same test observations across all arms.
Report paired differences, ROC-AUC, average precision and retrospective
TPR at FPR <= 0.1% for each compromise mode and role. Diagnostic
thresholds are never deployed. Five repeats are exploratory; no
claims of statistical significance or information-theoretic bounds.
No new CPU dependence introduced into the specialists. Existing
conventional channels can still use CPU telemetry. No claims of
reliable detection for an actually unobservable compromise.
Outputs four figures 49–52, CSV and XLSX. Individual jobs 15-min limit.
