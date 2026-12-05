# V24 — refinement of frozen V23-A

Primary detector: V23-A (balanced), commit 7e377157aeb94a22b212cfb306cb20e6acf4fc1c, Actions run 47510822728.
Immutable reference artifacts: v23-model 15929314911 and v23-calibration 15929601682.
Frozen cut 0.9678545648246454, keep_report=false; independent policy mismatches remain unconditional.
V23-A is the reference even if no V24 candidate meets calibration constraints.

Fresh 12 TRAIN 112001..12, 12 CAL 112101..12 and 12 paired TEST seeds 112201..12.
48 independent 24h condition realizations (1152h; 576h held-out test).
No V23 test inputs used for fitting or calibration. All previous weights remain unchanged.
Add 78 causal score derivatives, maxima and dispersion features to the 138 V23 features;
HGB with training-only emphasis on hard normal and missed positive observations using frozen V23-A scores.
Compare convex mixtures of reference and new scores. Select threshold/mixture on CAL only:
strictly improve pooled recall and FP, no increase in pooled unsupported notifications,
and no regression in either condition on recall, FP and unsupported notifications.
If infeasible, report null selection and replay exact V23-A. No test tuning.
Report paired held-out bootstrap, per-class episode coverage, operational rates, and raw predictions.
This is simulation only; targets are not measured improvements until CI completes.

## Recovery after matrix defect
Run 47514027290 completed fit but omitted CAL 112111 and duplicated CAL 112112.
The recovery workflow uses the exact trained model artifact 15930866126, 11 explicitly pinned CAL artifacts (15929549584, 15929813122, 15930212285, 15929439221, 15929518895, 15929903927, 15930223784, 15930382225, 15930233578, 15930094271, 15930077908), generates only CAL 112111, and reuses the 24 untouched TEST artifacts from the same run. The duplicate 112112 artifact is excluded; no seed substitution or test tuning. Manifest/hash checks and split separation are unchanged.
The full matrix is corrected and tested for exact membership and uniqueness. The [resume-v24] commit suppresses the redundant full workflow once.
Post-test descriptive error analysis saves per-kind and per-world paired gains/losses (detection, not typed diagnosis). Attack/fault categories may overlap; do not sum them as disjoint classes. Normal role strata and joint categories are disjoint. Results cannot be used to select V24 thresholds; any later tuning requires fresh holdout seeds.
