# V20: joint calibration of the integrated architecture

V19 completed (47503925658, artifact 15926330606). Integrated vs
base on combined TEST: 21673/26251 vs 19888/26251 positive windows;
586/51269 vs 550/51269 normal FP. Standalone report 48/48, config
42/48, all 24 mixed subepisodes detected. Selective compromise veto
removed 170 true compromise windows vs one false positive, and
reduced correct attack detection within overlap from 20/24 to 2/24.
Reject the veto as a default policy. Keep raw class alarms and
separate physical evidence. Detection is not identification of intent.
V19 edge evidence 81/81 scheduled, 79/79 unique physical episodes;
zero edge FP, not a node-level classification metric.

V20 freezes V12-B weights, V9 evidence model and V17 report rules
(without selective veto), V18 policy and V13 edge rule, same 1227
features and V19 simulator. No fitting and no new fault mechanisms.
Only empirical per-head thresholds and V9 evidence cut recalibrated.
Joint calibration explicitly includes fixed report/policy alarms in
the exact normal-union bitset constraint and any-detection objective;
competing cause constraints unchanged in form. 0.7% primary normal
and competing-cause budget; then V9 cut within 0.8% joint normal and
nonexposure budgets. Fixed independent evidence cannot be silently
disabled. Fail if fixed alarms alone exceed CAL budget. Search is
finite deterministic coordinate ascent, not global optimization.
Prior A.choose default behavior unchanged. No guarantee of 1% in
new populations. Two arms, V19 frozen cuts vs new joint cuts.

12 new CAL worlds (100101..112): one world per load x lifetime x
control/combined stratum. 12 new TEST seeds (100201..212), two per
load x lifetime stratum, repeated in both conditions. Total 36
six-hour worlds =216 hours (72 CAL,144 TEST). CAL downloads only
CAL artifacts. Matched TEST worlds verify background digest,
old schedule, metadata, model and calibration digests. Combined
worlds have 96 standalone report, 48 report/compromise overlaps
and 96 service configuration episodes across all TEST seeds.
No change to original attack and technical families. Neither
V19 nor V20 TEST used to select cuts. Independent edge observations
separate, not artificially assigned to nodes.

Report overall/per-world normal FPR, competing-class constraints,
per-head episode and window counts, joint matrix, mixed subepisode
diagnosis, edge-level results, and matched seed-pair bootstrap
intervals for change in overall recall, normal FPR and attack
episode recall. 10000 resamples within six workload/lifetime
strata, two seeds per stratum; intervals describe conditional
uncertainty in the synthetic design, not population guarantees.
No inference based on treating windows as independent samples.
No after-TEST selection rule; both arms retained even if new cuts
miss the target. Timing includes loading and batch inference,
not online latency. External observer network costs, real equipment,
other failure mechanisms and multiple overlapping technical causes
on one node remain unvalidated.
