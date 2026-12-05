# V21: operational notification replay and measured wire overhead

V20 succeeded (47504997955, artifact 15927080208, calibration
15926760678). Joint threshold calibration reduced combined normal
FP 992 -> 607 / 114356 (0.8675% -> 0.5308%), recall 44781 ->44386 /
52924 (84.61% ->83.87%), attack episodes 574 ->580 /672.
All 24 TEST worlds meet overall 1% normal FPR, one control
processor competing-cause constraint still violated. Combined
report 96/96, config 85/96, overlap any 48/48, attack 36/48;
edge scheduled 160/160, unique 159/159. Freeze architecture
and threshold manifest; no selective compromise veto.

V21 replays archived exact TEST predictions, not a fresh validation.
No retraining, new selection, threshold changes or simulation.
Use original dissertation PERSIST=3 and COOLDOWN=20 windows.
Two explicitly different confirmation policies: any incident alarm
in each of three contiguous windows (possibly different channels);
or one channel positive in each of three contiguous windows.
The saved generic channel is already a union of generic and independent
evidence; do not pretend its constituent decisions are separable.
All cause-head flags and separate report, policy and processor-exposure
evidence are kept. Shared cooldown per seed/node; no future or labels
in notification decisions. No need to assign a winning cause.

Report raw and confirmed notifications separately. Unsupported strict
notification: no individual scheduled attack or fault covers all
three confirmation windows. Also count normal-at-dispatch separately.
Episode coverage requires notification within that episode after
three windows in it, without requiring the same cause for general
incident detection. Typed coverage requires the corresponding confirmed
head; new report/config families use evidence, not true cause.
One shared cooldown can suppress a second real incident. Quantify
eligible vs notified episodes, rather than silently counting all
confirmed windows as notifications. Target-only labels may omit
collateral effects. Daily-equivalent rates use actual post-warmup
observed duration, not 24h experiments; original 20/2 per day
budgets are not guaranteed and may be inappropriate for combined task.
Separate edge results retained, no edge notification cooldown study.
Report measured KIE and active probe wire bytes per simulated world
hour and batch scoring seconds; external telemetry network,
feature generation, instrumentation CPU, deployment latency excluded.
Pinned source checksums and recomputed raw confusion. Export summary,
per-event/per-episode CSVs and operational Markdown tables.
No new independent performance claim and no universal fault detection.
