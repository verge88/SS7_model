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
