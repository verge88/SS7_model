# v0.40 — graph prediction residuals and sequential evidence

Use existing 80 TRAIN and 80 CAL worlds from v0.38, frozen v0.37
holding-time fit and frozen v0.38/v0.39 classifier weights and policies.
New TEST seeds 81001–81010, six matched conditions (nominal, weak, zero,
background, weak+background, zero+background); 60 new test worlds,
1440 hours, 560 episodes per condition. Verify identical scenario schedule,
offered background digest and labels within each paired replicate.
No changes to simulation or attacks; no v0.38/v0.39 TEST observations
used to fit or calibrate this experiment.

For 16 selected reported traffic and peer discrepancy signals, compute
causal one-step EWMA forecast (span 40, strictly previous data), prior
EW standard deviation (span 60), and standardized innovation with
fixed floor. Use configured monitored adjacency (no seed as a model
feature) to obtain the current fresh-neighbor mean innovation,
relative innovation and neighbor support. Accumulate absolute innovation
with leaky CUSUM-style recurrence, drift 1.5, decay .9, cap 25, reset at
missing or discontinuous windows. 64 new features, no raw CPU telemetry
or privileged tap fields in the graph specialist. Existing network
features retained. Train four role-conditioned binary HGB classifiers
on the same labeled TRAIN worlds, including 2500 additional hard benign
candidates per world selected by largest accumulated residual. Median
imputation TRAIN only. All other heads frozen.

Five arms: Graph Hybrid combines new network specialist with frozen
Corroborated Hybrid channel via max; Sequential Graph Hybrid also adds
bounded leaky accumulation of the new network score (drift .5, decay .9,
cap 4, mapped by 1-exp(-state/1.5)); Corroborated Recalibrated is a matched
reference; frozen Corroborated Hybrid and Adaptive Hybrid reuse original
v0.39 cuts. All new variants use same CAL 8 raw/1 notice limits per world,
same joint role-threshold search, three-window confirmation, twenty-window
cooldown and operational budgets 20/2. One threshold vector across regimes,
no TEST tuning. The two temporal operations are distinct: residual
accumulation is part of graph features, score accumulation is the extra
sequential variant. EWMA is a simple forecast, not a learned GNN.

Post-hoc observability audit: 10 additional zero-CPU shadow worlds with
only truthful compromise episodes suppressed using the existing simulator
flag, same topology/seed/offered background digest, no use of shadow
information by the detector. Compare 16 network observation fields at
matching node/windows with fresh KIE in both worlds. Report fraction
changed and normalized absolute difference for affected episodes versus
normal windows. Suppression removes the abstract extra workload, and
shared stochastic transport can change observations elsewhere; this
is a descriptive simulator counterfactual, not a causal isolation of
every field nor evidence of real-world detectability. Do not equate
absence of additional CPU work with absence of observable consequences.
An actually unobservable compromise remains unidentifiable without
additional independent evidence. No new attack mechanism or engineered
label-dependent observable added.

Aggregate mean/SD by condition, worst per repeat, typed compromise
and truthful recall, alarm rates, budget compliance, paired Wilcoxon
tests with Holm correction within condition/metric families. CSV/Excel,
figures 41–44 using original publication module in PNG/PDF/SVG. Report
10 audit worlds separately (240h), total new simulation 1680h.
