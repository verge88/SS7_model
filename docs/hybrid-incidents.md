# V8: full-feature Hybrid HGB-KIE extension

V7 result: run 47371542535, artifact 15858564946. Route fault recall
23/32 -> 32/32 episodes, 461/880 -> 849/880 windows, 38 -> 0 FP.
Attack episode detection 176/224 in both arms. Normal FPR 240/40742
-> 186/40742. Memory leak detection 19/48 -> 12/48, processor fault
5/56 -> 7/56. These remaining limitations motivate returning to the
thesis architecture rather than further increasing the fault catalog.

V8 reuses actual Q.load and B.full_columns feature extraction, and
C.hgb, C.fit_one, C.specialist and C.role_score. Assert 1181 KIE
columns; 38 external-observer features from V7 give 1219 total.
Drop local/tap columns before feature extraction; ground-truth
metadata retained only for training/evaluation. Six-class multiclass
HGB and four role-specific binary compromise models, five fault heads,
one any-incident head. Fit role heads on fresh TRAIN reports including
technical negatives; prediction only when a fresh report is available.
Use max(main compromise score, role specialist score) BEFORE allocating
a common compromise threshold. This differs from thesis separate
channel cuts; therefore V8 is an adaptation, not a reproduction of
the original trained detector or operational budget.

Paired factorial: KIE-only main, KIE-only hybrid, KIE+health main,
KIE+health hybrid. Within each feature arm share all trained models
and scores; only role score fusion differs. Across arms use exact same
training sample (all abnormal rows + up to 2500 ordinary rows per
world), CAL and TEST. Six TRAIN, three CAL, six TEST, 6h each = 90h.
Each split includes moderate/busy/peak traffic profiles; new seeds only.
Same V4 calibration with joint empirical 1% window budget and competing
cause constraints per CAL world. Test budgets not guaranteed; report
per-profile and per-world metrics. Main and role models median-imputed,
technical/general HGB retain native missing-value handling as V7.
Separate 120-minute jobs preserve outputs and models; aggregate verifies
input file hashes and exact prediction metadata. Does not tune using
TEST data. The original memory capacity and fault intensities have
not been recalibrated for higher traffic profiles, making this a
synthetic stress study. No new fault classes in V8. Generic config
faults, memory allocation lifetime instrumentation, cause identifiability,
external telemetry transport cost, and full 24-hour multirepetition
validation remain open. No real protocol attack traffic.
