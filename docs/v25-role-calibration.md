# V25 — robust node-role calibration of frozen V23-A and V24

Primary reference remains V23-A from run 47510822728 (model 15929314911; calibration 15929601682).
V24 model from 47514027290 / 15930866126 and selected calibration from 47515888600 / 15930628808 are frozen comparators.
No fitting, no changes to simulator or observers. Fresh CAL 113101..113124 (24 worlds, 576h), TEST 113201..113212 paired control/combined (24 worlds, 576h).
No previous test data used for calibration. V24 error report motivated the architecture only.
Four disjoint functional roles SP/STP/SCP/IGW; select convex fusion weight, role-specific cut, instantaneous or causal 2-window corroborated score (strong isolated evidence remains possible with a .035 margin).
Policy mismatches unconditional. Report warnings are not automatically promoted. No extra labels or node IDs in decision; node ID only maintains causal continuity.
Calibration candidates must not increase FP or reduce TP or IRSF detection within either condition for each role; per-world FP bounded by reference plus max(1,10% of baseline FP); top 40 raw candidates checked for unsupported notifications per condition and pooled.
Global acceptance: at least 10% pooled FP reduction, higher pooled recall, no rise in unsupported notifications on CAL. Null selection explicitly replays V23-A. Targets do not guarantee transfer.
Paired independent test of frozen V23-A, V24, and candidate; raw detection, typed episode metrics, daily operational budget, paired stratified bootstrap, error decomposition. No tuning on test. Edge evidence remains independent, no node mapping assumed. No physical deployment.
