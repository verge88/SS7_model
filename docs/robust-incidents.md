# V12: mixed-condition training and joint robust calibration

V11 completed (run 47389650642, artifact 15868154671). In standard vs
long_tail paired TEST the frozen combined model retained 72/72 memory
episodes (2104/2268 -> 2122/2268 windows), but memory false alarms rose
12 -> 384 and joint normal FP 467/61686 -> 1093/61686 (0.757% -> 1.772%).
All six long_tail worlds exceeded the 1% normal budget. The independent
degradation channel detected 144/144 compromise and 84/84 processor
fault episodes under each condition; this is exposure evidence, not
correct attribution of intent. This negative robustness result motivates
V12; no V11 data are used for fitting or calibration.

V12 retains the V11 simulator and 1227 features unchanged. Six fresh
TRAIN and six CAL worlds, each containing exactly one world for every
combination of three workload profiles and two lifetime conditions.
Six new TEST seeds, repeated under both conditions, for 12 TEST worlds.
Total 24 runs of six hours = 144 simulated hours. Test seeds are
disjoint from all earlier V8--V11 splits. Paired TEST worlds have
matched offered background and fault schedule; realized traffic can differ.

Compare three configurations on identical TEST worlds:
- frozen V11 (all source scores and cuts unchanged);
- same source scores, new joint calibration only;
- retrain all 11 cause/generic models on the mixed TRAIN distribution,
  including the six-class main HGB, four compromise specialists,
  five technical heads and generic head; same 1227 feature pipeline,
  role specialists use the original report-only subset. Same sampling
  and weighting policy as V8/V10, not identical training data.
  V9 pooled physical evidence model stays frozen in all arms.

For the latter two arms, allocate primary thresholds with exact
per-world competing-cause and normal-union empirical budgets of 0.7%,
then calibrate the separate physical-evidence threshold against the
remaining joint 0.8% normal budget and a 0.8% exposure negative budget.
Strict exceedance; unavailable evidence not positive. The 0.2 percentage
point reserve relative to nominal 1% is a design choice, not a population
guarantee. Original calibration functions retain their 1% default.
No TEST rows downloaded by calibration job. Verify source model
checksums and newly trained model checksum. Frozen evidence can add
UNKNOWN but does not modify cause decisions. Report per-world budget
violations at nominal 1%, per-head class recall, joint diagnosis and
competing-cause errors, physical exposure recall separately, and all
predictions. No significance claim based on six pairs. No assertion
that calibration-only or retraining will meet TEST budgets.

The synthetic lifetime distributions are not real equipment measurements.
General config failures, unseen fault families, improved link diagnosis,
causal identifiability and overhead of external instrumentation remain
open. Do not equate any-alert recall or exposure recall with accurate
cause attribution. No real protocol attack traffic.
