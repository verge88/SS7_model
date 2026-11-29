# v0.41 — KIE transaction-observation pilot

Five repetitions, targeted information-content experiment, not final
confirmatory benchmark. 4 fresh TRAIN + 4 fresh CAL worlds per repeat
(each one of nominal, weak, zero, benign background), 3 TEST regimes
(nominal, zero additional processing, weak plus benign background).
Extended KIE worlds have the existing stage observation flag enabled;
15 paired original KIE worlds use identical test seeds and parameters
without stage observations. 45 distinct base scenarios, 70 24-hour
simulations, 1680 modeled hours. 280 episodes per condition per detector.
Test cases in different regimes share seeds and must not be pooled as
independent episodes. Holding-time fit, hierarchy, workload, attack
surrogates and processing telemetry unchanged. No new attack mechanism.

The existing abstract simulator records per-service stage counts on the
signalling nodes; these counters are measured with the existing
observation error and encoded in authenticated KIE. They represent
symbolic stages, not decoded real protocol transactions. Counts are
available only with fresh reports. Derive log counts, trailing
ten-window smoothed proportions and deviations from a strictly prior
120-window reference: 108 additional features from 36 counters.
No privileged tap, hidden simulator metadata, absolute CPU telemetry
or labels in the new specialists. Role-conditioned HGB, same
hyperparameters, sampling and TRAIN-only imputation. New network and
extended specialists differ only by feature set and use identical
TRAIN rows. Stage-only specialists support diagnostic ROC/AP, not
deployed alarms. The old v0.38/v0.39 classifiers provide conventional
heads and Corroborated Hybrid scores. Four operational arms:
Matched Network Hybrid (base specialist plus frozen corroborated
scores), Extended KIE Hybrid (same plus additional feature information),
Corroborated Recalibrated (no new specialist, extended transport,
matched calibration), Original KIE (original report format, frozen
v0.39 weights/cuts). New arms use common CAL budgets 8/1, operational
20/2, existing persistence and cooldown. No test tuning.

On TEST compare all three new specialist score families for truthful,
partial, adaptive compromise vs normal windows, by role and pooled.
ROC-AUC, average precision and retrospective TPR at FPR <= 0.1%
are exploratory separability measurements; they do not define thresholds.
This is not an information-theoretic bound. Compare matched network
and extended detector using paired differences; n=5 is a screening
pilot, do not claim statistical significance. Test topology, offered
background digest and truth schedule verified between original and
expanded KIE; transport state may differ because reports have additional
payload. Report measured bytes across links, management bytes, KIE
delivery, link utilization and RTT. These are simulation metrics, not
measurements on operational SS7. No empirical CPU or stage telemetry
reference data available. Four plots 45–48, XLSX and CSV. Job limit 15 min.
