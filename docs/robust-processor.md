# v0.38 — robustness to processor-domain variation

Follow-up to v0.37, whose nominal recall was 95.89% but whose recall and
false-alert budget collapsed under processor shifts. No new attack
mechanisms, no changes to attack composition, no privileged observations.
The empirical holding-time calibration is frozen from artifact 15280961870.

## Design

10 independent repeats with 8 TRAIN worlds, 8 CAL worlds and 5 paired
TEST conditions. New seeds 74000 + 100*slot + run (slots 0–16). TEST
conditions share one seed per repeat, topology, scenario schedule, and
offered normal workload; verify exact equality of label metadata and
background digest. The engine is unchanged. 170 unique seed combinations,
210 simulations, 5040 modeled hours. Across conditions, each detector
has 560 test episodes per condition; do not treat the five paired
condition copies as independent episodes. TRAIN, CAL and TEST seeds
are disjoint and not used by v0.37.

TRAIN covers nominal and background with attack-associated processor
scales drawn uniformly from [0.7,1.3], weak from [0.1,0.5], zero exactly
0. Each condition has two worlds, mixed across offered-load profiles.
CAL covers the same four regimes at scales 1, 0.25, 0 and 1 plus background.
TEST: nominal, weak, zero, background, and an unseen combination
weak+background. Background noise mechanism is the unchanged v0.37
label-independent workload, not an empirically calibrated distribution.
The last combination is not used in training or threshold search.

## Detector arms

* Robust HGB: original multiclass HGB, re-trained on the mixed TRAIN.
* Robust Hybrid: same main HGB plus fresh-report role-specific specialist.
* Robust HGB No CPU: exclude direct processor fields and derivatives.
* Evidence Hybrid: conventional attack heads from robust full HGB;
  compromise head and role-specific binary specialist trained using
  own-node, peer, zone, temporal, transport observations with no direct
  CPU telemetry. This is a feature-channel separation, not a proof of
  statistical independence; traffic may still reflect processing effects.
* Nominal HGB and Nominal Hybrid: frozen v0.37 weights and thresholds,
  evaluated on the same fresh paired TEST worlds. No further tuning.

All new fits use identical sampling, episode/class weights, TRAIN-only
median imputation, existing HGB hyperparameters and same per-run model
initialization seeds within group. All supervised labels are synthetic
episode labels used only in TRAIN/CAL/evaluation. No condition, seed,
attack metadata, processor scale, tap or simulator ground truth in model
inputs. Same persistence, cooldown, CAL limits 12/1.5 and operational
limits 20/2. One threshold vector must satisfy the CAL limits in every
CAL world; no condition-specific thresholds. Frozen controls are not
recalibrated. Report overall and macro episode recall, typed compromise
and truthful recall, F1, false alert rates, per-condition budget
compliance, worst-condition metrics per repeat. Paired Wilcoxon tests
with Holm adjustment within condition/metric families. Bootstrap
intervals are exploratory.

No attempt to manufacture an observable signature for a compromise
without observable consequences. If the observations coincide with
normal operation, the detector cannot identify that case reliably.
Report the zero condition separately and distinguish missed events
from wrong-class alarms. No real operator attack/CPU data available.

Outputs: CSV, Excel, 4 figures (33–36) using plot_ss7_print.py in
PNG 600 dpi, PDF, SVG. A targeted six-arm robustness benchmark;
full 16-arm comparisons remain in v0.37. Individual job timeouts
15 min, total workflow may take substantially longer.
