# V14: unseen technical reporting failure

V13 completed (run 47398369414, artifact 15873957965). Frozen V12 link
head detected 55/83 scheduled episodes (2062/3148 intervals).
Confirmed direct edge evidence 83/83 in both standard and burst-mask
conditions (2914/3148 and 2665/3148 edge intervals, zero FP out of
181812 nonfailed edge intervals). Unknown 7331 and 20956 edge windows,
including 144 and 359 failed windows. Confirmation median one window
from labeled onset. Different inference objects and confirmation rules;
not a same-task classifier superiority claim.

V14 adds a new technical report-cache freeze to the simulator, not
to the trained classifier label space. Software reporting cache retains
the last completed snapshot while actual counters are still measured
and the ordinary KIE polling path operates. The cached report can be
carried by a fresh authenticated envelope; actual delivery depends on
transport. Recovery returns current snapshot. The fault is synthetic,
not a real equipment or protocol implementation. Eight standalone
episodes per world (two per node role), duration 20-35 windows, no
same-node overlap with any old scheduled attack/fault or normal event.
Other nodes can still have simultaneous incidents. Report contents
may not always differ from a fresh measurement; record changed count.

Six new seeds, one for each workload x lifetime combination, repeated
with and without this new fault (12 runs, 72 model hours). The paired
control has identical offered background, previous fault schedule,
attack labels, topology and all nonnovel labels. Actual traffic and
transport may differ because control payloads can differ; no assertion
of identical realized outcomes. New label only in experiment metadata.
Same original 1227 features; no additional features, no model fitting
or threshold calibration. Pinned V12-B and V9 model artifacts with
checksum verification. V13 edge evidence not changed or included in
node-level evaluation.

Evaluate matched node/time intervals in fault and control worlds:
any alert, generic unknown cause, attack alarm, known technical alarm,
fresh KIE availability, per-role counts and three-consecutive-window
episode recall. Any known technical diagnosis on novel standalone
intervals is unsupported as a specific class; attack attribution is
false, even if a generic anomaly is correctly detected. Unknown means
an alarm with no supported trained cause, not proof of an unseen fault.
Compare transitions on matched episodes. Full legacy-class and normal
metrics recorded separately; pooled FPR is not a guarantee. A
non-alarm is not proof of normality. Report freeze alone is a limited
test of generalization to an unseen family, not universal OOD detection.
No new independent hardware telemetry or accounting of runtime overhead.
