# v0.44 — specialized compromise models and hard-normal mining

v0.43 did not improve recall; its empirical rank transform saturated and
temporal averaging reduced low-FPR diagnostic TPR for Truthful. Retain
raw probabilities and original corroborated model (v0.38 + v0.39).
No new telemetry or attacks. Hierarchy and KIE unchanged.

Compare five arms on identical held-out worlds:
1. frozen corroborated channel, recalibrated;
2. fused with new role-wise pooled HGB, uniform normal sampling;
3. fused with role-wise HGB split by truthful vs partial/adaptive labels,
   uniform normal sampling;
4. split HGB with hard normal sampling;
5. split HGB plus ExtraTrees, same hard normal sample and feature set,
   average corresponding expert scores then take maximum. ExtraTrees is
   used instead of CatBoost to avoid introducing another dependency.

All new specialists use the same existing no-direct-CPU network feature
set; original conventional and corroborated channels are unchanged and
the latter can use adaptive processor residuals. Mode labels only define
the supervised targets in TRAIN; they are never inference features.
All fresh attack-labeled TRAIN rows retained; same 1250 normal windows
per role per world, half shared random and half either random or top
frozen corroborated scores, without duplicates. Other attack modes and
classes are negatives for each respective expert. Normal negatives
receive 80% of negative mass (100% if no other labeled episodes);
remaining weight distributed equally over other episodes. Each positive
episode gets equal weight; binary classes balanced. Median imputation
TRAIN-only. ExtraTrees uses existing sklearn dependency, 80 trees,
max depth 16, min leaf 10, square-root feature subsampling. No model-specific tuning on
test outcomes. Score max with frozen channel preserves existing
evidence before recalibration (cutoffs may change).

5 repeats, 4 TRAIN and 4 CAL and 3 TEST paired conditions per repeat.
55 simulations, 1320 modeled hours, 280 episodes per condition. Seeds
94001–94705 and 95001–95005 disjoint from all earlier test sets.
Same nominal/zero/weak+background TEST scenarios; 4 TRAIN/CAL regimes.
Use separate calibration 8 raw/1 notice per day, TEST limits 20/2.
Three-window confirmation and 20-window cooldown unchanged. Same
joint search per arm. Exact paired label and background digest checks.
Report recall, typed compromise and mode recall, F1, false alarms,
per-run joint budget, raw expert separability and paired descriptive
differences (5 exploratory repeats, no significance claim).
No real operator observations; cannot guarantee detection where
observations are indistinguishable from normal. No simulated
attack-conditional instrumentation added.

Outputs plots 57–60, CSV and XLSX. Job limit 15 min; total may be longer.
