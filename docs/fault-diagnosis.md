# Fault diagnosis pilot
Branch-only opt-in extension, no changes to historical default simulation.
Existing five attack classes and their schedules retained. Link_failure was
previously a benign disturbance; it is now an independent technical label
when technical_faults=True. Additional standalone processor faults and link
failures, and six processor faults overlapping compromise per world.
The physical processor derating mechanism and severity grid are shared with
compromise; there is no synthetic fault-identifying feature. Link failure
labels denote the scheduled target node, not every affected neighbour.
Pilot uses legacy traffic profile, three-zone hierarchy, 30 s windows, real
simulated KIE transport, fresh-peer features, report age and causal histories.
Train four 6h worlds, calibrate two, test two. Independent binary HGB heads
(attack, link failure, processor fault) and an attack-only comparator.
Strict thresholds calibrated at 1% per head and negative stratum per CAL world.
No claim of a joint 1% budget. Report joint confusion, competing-cause
errors and three consecutive same-head episode detection without cooldown.
This is a pilot with reduced features and aggregate attack head, not the
published Hybrid HGB-KIE. No measured memory/process/restart telemetry yet.
No real SS7 payloads or operational infrastructure. All results synthetic.

## Pilot correction after run 47317554474
CAL seed 81101 exhausted the original random episode placement. The opt-in
scheduler now searches all legal positions on nodes of the same role after
1000 unsuccessful attempts. All eight seeds and original class counts are
retained; no test-driven seed replacement. Fallbacks are recorded in transport
metadata. Regression tests cover all eight worlds and original schedule equality
where feasible. Predictions now retain raw scores and class-conditioned counts.
No thresholds or HGB hyperparameters changed. Overlap uses max of the two
processor stresses, so it is a deliberately confounded label case, not evidence
of additional physical degradation from two simultaneous independent causes.
