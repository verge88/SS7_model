# v0.35 learning curves

Retrospective learning-size analysis of v0.34, using the exact same ten
independent repetitions, nested prefixes of 2/4/6/8 TRAIN networks (48/96/144/192
modeled hours), eight fixed CAL networks, and one fixed TEST network per
repetition. The intermediate points are newly fitted and calibrated; the
8-world endpoint comes directly from the archived v0.34 metrics. All five
configurations use the same TRAIN samples, estimator settings and CAL policy
as v0.34. No threshold or estimator selection on TEST. Because these TEST worlds
have already been evaluated, this is a retrospective learning curve, not
another independent validation. Increasing the prefix changes both data
quantity and diversity of network realizations. Compare models within each
repetition; curves show mean and sample SD over ten repetitions, not standard
error or a confidence interval. Error bars clipped only at physical bounds;
exact SDs are retained in tables.

Models: Hybrid HGB-KIE, HGB + KIE, HGB (no peer), Cascade, Random Forest.
Plots 21 (episode recall), 22 (window F1), 23 (raw false alerts and budget
compliance) use apply_style and Out from the original plot_ss7_print.py.
PNG 600 dpi, PDF, SVG, CSV and XLSX. The x-axis denotes training simulation time,
not wall-clock training time or epochs. One point consists of ten paired runs.
The 8-world endpoint's sampled row count is unavailable in its summary;
reported as missing, not estimated.

## Artifact recovery
First run 46172951047: 24/60 fit jobs succeeded, 36 failed because the
cross-run artifact listing returned only 300 of 332 entries. All original
world archives remain available. The recovery uses an exact ID manifest
from all four API pages, verifies each ZIP and required observed.pkl,
reuses 24 successful model archives, and downloads only needed TRAIN/CAL/TEST
worlds. No change to model settings, data, seeds, or graph calculations.
