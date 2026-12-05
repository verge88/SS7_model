# V22 — independent long-horizon validation

Freeze V20 integrated architecture, both threshold sets, V12-B weights,
V9 model, V17 bounded reporting rule without compromise veto, V18 policy
audit and V13 edge rule. V21 notification persistence=3, cooldown=20.
No training, calibration, or tuning on new data. Pin four source
artifacts and verify SHA256 manifests. Only backward-compatible change
to V8.generate is an optional hours argument, default remains 6.

24 new independent seeds 110201..110224, continuous 24h worlds, paired
control/combined = 48 worlds, 1152h; 6 new independent seeds
110225..110230, continuous 48h worlds, paired =12 worlds, 576h.
Total 60 worlds, 30 independent pairs, 1728h held-out simulation
(12 times V20 test 144h). Four seeds per workload/lifetime stratum at
24h, one per stratum at 48h. Initial 40 windows excluded once, no
reset at midnight. Same counts per realization: 56 attack episodes,
old technical families, 8 standalone partial report failures, 4
report/compromise overlaps, 8 service-policy failures in combined.
Consequently 48h has half the scheduled incident density of 24h;
V22 is not a controlled isolated duration effect and not constant
density scaling. It deliberately tests longer normal exposures.
No full/intermittent report freeze in this integrated series.
Paired control/combined share topology, offered background digest,
attack labels, old fault schedule; realized traffic may differ.
All 60 worlds must succeed before aggregate. Per-world inference
avoids concatenating all feature matrices; feature generation and
inference run in separate processes to limit memory. 48h runner
memory/runtime feasibility not guaranteed; fail explicitly.

Compare original V19 thresholds vs joint V20 thresholds on identical
data. Report pooled/per-world and per-day metrics, class episodes,
separate physical edge/exposure evidence, mixed joint matrix, normal
FPR violations and competing-cause constraints. V21 notification
metrics on both policies, raw normal alarms/day, unsupported strict
notifications/day, comparison to 20/2 original dissertation budgets.
Same-channel includes aggregated generic alarm, so not entirely
separable physical channel. Notifications do not prove cause;
strict support uses scheduled target labels and may miss collateral
effects. Daily rates use observed duration, including partial first
day. No assertion that 1% FPR implies acceptable daily alert burden.
Bootstrap 10000 paired stratified resamples within 24h group,
four seeds per stratum; 48h group descriptive only (one/stratum).
Do not pool 24h and 48h to hide differing incident prevalence.
Record simulated KIE/probe wire bytes and batch compute time,
not full external telemetry overhead or real online latency.
Save per-world compressed predictions, notifications, episode and
edge CSVs, source manifests, transport JSON, and aggregate tables.
Raw feature matrices hashed but not uploaded to reduce artifact storage;
regenerate using pinned code and seeds. No real protocol traffic.
