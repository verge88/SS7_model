# V23 — causal temporal fusion for detection and alarm budgets

V22 completed 1728 simulated test hours. Combined 24h V20 joint cut
recall 81.877%, FPR .18782%, 99.59 raw normal alarms/day, 3 strict
unsupported notifications/day. Combined 48h recall 82.376%, FPR
.15887%, 86.43 raw normal/day, 2.18 unsupported/day. Relative FPR
target met in every world; original daily raw budget not met.
Do not treat V22 test as training or calibration.

V23 retains simulator, original 1227-feature models and V20 cuts.
Train one new binary HGB fusion model on independent 24h observations.
Inputs: all 11 frozen head scores, pooled processor exposure score
(missing kept missing), bounded report evidence, current 46 independent
health/lifecycle quantities, selected KIE observations, policy audit
and role one-hot. For 13 score/evidence streams, current value,
lag1, trailing mean/min over 3 and 10 windows, no future information.
Total 138 features (78 score features +46 health/life +5 KIE/processor
+5 observer/policy +4 role).
No seed/node IDs, timestamps, labels, modes, schedule or truth in
features. Label is any scheduled attack/fault. All rows used, weights
equalize worlds and binary classes. HGB 180 iterations, lr .06,
31 leaves, min80, L2=9, no early stopping.

Fresh 12 TRAIN 111001..12, 12 CAL 111101..12, each 6 control and
6 combined, one per load/lifetime/condition stratum. 12 fresh TEST
seeds 111201..12 paired both conditions. All worlds 24h, 48 worlds
=1152h total: 288h training, 288h calibration, 576h held-out TEST.
Same schedules and offered background verified within TEST pairs.
Fit downloads TRAIN only; calibration CAL only. Frozen sources
and new fusion artifacts hashed. No test tuning.

Candidate threshold grid from normal CAL scores, pooled and
per-world absolute budgets. Independent policy mismatch always
raises alarm; report warning either always raises alarm or enters
learned fusion only, selected exclusively on CAL. Raw report,
processor and cause scores remain visible. New detection alarm
gates emitted class assertions; no special compromise veto.
May lose true diagnoses, measure class episodes and confusion.
Balanced: maximize recall among candidates with <=75% baseline
pooled FP, no per-world FP increase, no increase in pooled strict
unsupported notifications. Strict: maximize recall subject to
each CAL world <=20 raw normal alarms/day and <=2 strict
unsupported notifications/day. If infeasible, explicit null
selection, replay baseline, not claim constraints achieved.
No guarantee recall improves or budgets transfer. The composite
fusion decision is a generic channel, so its same-channel vs
any-union persistence metrics coincide; compare operational rates
but distinguish this from independent per-head confirmation.
V13 edge evaluation independent, never gated or mapped to nodes.
Report held-out recall, FPR, daily budgets, per-class and evidence
episode coverage, mixed confusion, 10000 stratified paired
bootstrap resamples (two seeds per stratum), raw/filtered
predictions. No physical deployment, no claim of arbitrary
unknown-fault recognition. V22 results remain untouched.
