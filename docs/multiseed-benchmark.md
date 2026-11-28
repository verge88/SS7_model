# v0.33 — 10 independent repetitions

## Protocol
Each repetition r = 1..10 regenerates five disjoint 24-hour networks:
TRAIN A seed 63000+r, TRAIN B 63100+r, STACK 63200+r, CAL 63300+r, TEST 63400+r.
All 50 network seeds are distinct; 1200 modeled hours, 240 test hours, expected
56 attack episodes per test world (560 total). All models in each repetition
share the same base training rows (all attack windows and 5000 sampled normal
windows per TRAIN world); model initialization seed 64000+r. STACK is used
only to fit the meta classifier; other models never learn from this world.
CAL and TEST are never used to fit model weights or preprocessing. Profiles
moderate/busy/peak are cycled; CAL, STACK and TEST profile is matched within a
repetition, TRAIN worlds use the other two profiles. Simulated topology is
independently regenerated. Evaluation is paired on the same TEST world.

## Models
Isolation Forest, One-Class SVM (RBF, 1600 normal training rows for runtime),
Autoencoder, VAE, LSTM-AE, Temporal-Attention-AE, Random Forest, Gradient
Boosting (classical gradient-boosted trees), Cascade (RF general + GB/RF
compromise specialist), Meta-Ensemble (logistic stacking of 8 base scores),
Hybrid HGB-KIE (multiclass HGB plus 4 role-specific compromise classifiers).
Controls: HGB + KIE, Cascade-Stage1, Cascade-Stage2, HGB (no processor),
HGB (no peer). All KIE feature sets use the current simulator. This is a
reimplementation of the algorithm families, not a byte-for-byte reconstruction
of an unavailable earlier experiment; feature dimensions, architecture,
training hyperparameters and operational thresholds differ. Neural models
train on normal observations only, including normal-only preprocessing;
sequence training requires all ten windows normal and within one node.
The VAE uses the latent mean for deterministic inference. Sequence start
padding uses only earlier/current rows, never another node or future values.

## Evaluation
Common 12 raw and 1.5 confirmed false alerts/day calibration constraints,
20/2 operational limits, 3 consecutive 30-s windows, 20-window cooldown.
Thresholds chosen independently from each CAL world and frozen before TEST.
The class floor is a search objective, not guaranteed. Binary anomaly
detectors do not receive credit for attack type classification. AUC-ROC,
average precision (AUC-PR convention), F1, precision, FPR, confusion matrix
and recall at 1% FPR describe windows (last is retrospective only).
Episode recall, macro and per-class recall, delay, daily false alarms and
budget compliance are operational metrics. All means and sample SDs use
10 independent runs (ddof=1); delay SD uses only defined run medians and
numeric table reports n. Two-sided Wilcoxon paired tests and Holm correction,
bootstrap paired mean-difference intervals. No claim of external validation.

## Figure provenance
ss7lab/plot_ss7_print.py is copied unchanged from
verge88/signal_network_sim_v2 commit 37e74ec436af25362d77bd06837935cd68dcf857,
path ss7/plot_ss7_print.py. Adapter multiseed_plots.py uses its grayscale
style, labels, output writer (600 dpi PNG + PDF + SVG), heatmaps, feature
importance, multi-seed plots and LaTeX export. It adapts the plots whose
original data contract differs: ROC/PR averaged by run, operational ablation,
pooled window confusion matrices, neural training curves, modes of compromise,
dataset statistics and threshold-relative cascade margins. Single-world
plots 08/13/14 use preselected run 1; remaining figures aggregate 10 runs.
Outputs 01–20 and table_mean_std.csv, tables_mean_std.xlsx, mean_std_numeric.csv,
all_seed_metrics.csv, all_seed_episodes.csv, significance.csv,
budget_failures.csv, plot_manifest.json and LaTeX tables. Individual run
artifacts retain complete test scores, training histories, feature importance
and frozen threshold/seed metadata.
