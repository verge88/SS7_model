# v0.39 — adaptive normalization and complementary evidence

Retain the v0.37 empirical holding-time calibration and the v0.38
hierarchical KIE simulator, attack families and learning hyperparameters.
Reuse the 80 TRAIN and 80 CAL worlds from run 46236632635; no v0.38 TEST
world is used to fit weights or cuts. Ten new paired test seed combinations
79001–79010, six regimes per seed, 60 new simulations, 1440 test hours;
560 episodes per regime, not 3360 independent episodes. Include two
unseen joint regimes weak+background and zero+background. Same topology,
offered background digest and truth schedule across conditions per seed.

Fresh authenticated report observations only. Decode log1p processor
counters, compute log1p(busy or queue milliseconds / processed messages)
on 5- and 20-window trailing blocks. Compare with median of preceding
120-block history shifted 20 windows and robust scale from trailing
median absolute residuals; this is a causal robust-scale approximation,
not exact rolling MAD. Compare with simultaneous leave-one-out role mean
when at least two other fresh observations exist. All 16 features use
only current and past observations; missing reports are masked. No
absolute CPU telemetry in the new specialists. Network evidence remains
available, including KIE, peer, zone and local temporal observations.
Hard benign TRAIN windows selected from high normalized workload
(2500 additional candidates per world, deduplicated), not TEST.
TRAIN-only median imputation. Four new role binary HGB classifiers.
Conventional attack heads and no-CPU compromise head are frozen v0.38.

Five evaluated arms:
- Adaptive Hybrid: max(existing evidence specialist, adaptive specialist).
- Corroborated Hybrid: max(existing evidence specialist, geometric mean
  of adaptive specialist and network compromise score). This is heuristic
  agreement, not independent probability or a guarantee of true compromise.
- Evidence Recalibrated: identical evidence-only scores with matched new
  calibration reserve, to separate effects of calibration and features.
- Robust Hybrid / Evidence Hybrid: original v0.38 weights AND thresholds,
  frozen on new test worlds.

New variants use 8 raw and 1 confirmed false-alert daily CAL reserves
on every CAL world (old 12/1.5). Operational constraints still 20/2,
three-window confirmation and 20-window cooldown. Same role-split joint
threshold search, no thresholds selected on TEST. Compare to matched
recalibrated reference as primary contrast. Report typed compromise and
Truthful recall, overall and macro recall, F1, false alarms, worst-condition
budget success and paired tests. No detection guarantee for a compromise
with no observable effect, no real CPU calibration, no hidden simulator
features, no fabricated additional attack evidence.

Outputs: CSV, Excel and four plots (37–40) in PNG 600 dpi, PDF, SVG using
the original plot_ss7_print.py. Individual jobs limited to 15 minutes.
