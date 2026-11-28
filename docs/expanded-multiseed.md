# v0.34 — expanded independent train/calibration

A controlled follow-up to v0.33. All 11 main algorithms and five controls,
feature definitions, simulator, KIE hierarchy, alert semantics, model
hyperparameters, and publication plot style are retained. The test data are
new; v0.33 results were used to motivate the larger training/calibration
design but not to tune thresholds on those test observations.

Each of ten repetitions contains 8 TRAIN worlds, 1 separate STACK world,
8 CAL worlds and 1 TEST world. Seed for slot j=0..17 is 65000+100*j+r.
TRAIN: slots 0..7, STACK: 8, CAL: 9..16, TEST: 17. Model seed 68000+r.
All 180 simulated networks are disjoint, 4320 modeled hours total, 240 test
hours, 560 expected test attack episodes. TRAIN and CAL cycle moderate,
busy, peak profiles; STACK and TEST profile is fixed by repetition.
Training uses all labeled attack windows and up to 2500 normal windows per
world; sequential AEs use 900 fully normal causal sequences per world.
Thus normal sample counts and sequence counts double vs v0.33, while the
positive sample count and diversity increase fourfold. The exact RBF
One-Class SVM still uses 1600 normal windows for computational feasibility.
Only the meta-model learns from the STACK world. No shared preprocessing or
weights across repetitions. All threshold selection is on eight CAL worlds,
jointly respecting 12 raw and 1.5 confirmed false alerts/day in **each**
world. Operational test limits remain 20/2. No test tuning.

Staged jobs bound individual timeouts to 15 minutes. Total workflow runtime
can exceed 15 minutes due to number of worlds, runner concurrency and
artifact transfer. World and intermediate scores have short retention.
Results include all previous 20 figures in 3 formats, Excel/CSV/LaTeX
tables, per-world CAL metrics and TEST metrics. Means and sample SD are
computed over ten independent TEST repetitions; one test world per run.
This compares training + calibration size jointly; it cannot isolate their
individual effects. It retains the synthetic processing-degradation model,
so it does not constitute external operator-data validation or establish
causal benefit of peer evidence. The no-peer and no-processor arms retain
the prior definitions. All model names match v0.33.
