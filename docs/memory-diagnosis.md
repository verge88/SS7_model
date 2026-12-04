# V6 resource retention diagnosis

V5 at aa039ee49f4d8423842b09cb6f8e4af325b2ec44, run 47363125029:
worker watchdog improved process-outage episode detection from 34/48 to 48/48.
Attack union episode detection 190/224 in both arms. With watchdog, link
30/47 and processor 15/56. Normal window FPR 299/38462 (0.7774%).
The processor cause remains difficult to distinguish from compromise.

This branch adds an opt-in synthetic memory-retention process: retained
normalized memory grows with processed data, shares a finite budget with
ordinary workload-dependent resident memory and stochastic cache growth,
and adds generic pressure-related processing cost. Reclamation after the
injection ends is gradual. 12 episodes per world, eight standalone and
four mixed with existing attack classes. This represents one possible
memory leak manifestation, not actual bytes, OS paging or a proven cause.
The independent observer reads noisy usage at the completed epoch, with
5% missing values. It cannot see retained fraction or allocation rate.
Resource pressure can be benign; the auxiliary direct pressure rule is
not proof of a fault. Separate management delivery is assumed, overhead
of resource telemetry is not included in the KIE byte budget.

Paired ablation: 340 V5 features versus 345 with observed resource usage,
validity and three past-only changes. Both arms include four technical
heads, five attack heads and a general incident head. Ten new six-hour
worlds (four TRAIN, two CAL, four TEST), disjoint from all earlier runs.
Same empirical 1% calibration constraints, independent frozen TEST.
Three-consecutive-window class-episode recall and joint cause confusion
are reported. No direct ground-truth fields or tap inputs.
No changes to default simulator or V5 branch. Prior model and results
remain intact. Full Hybrid HGB-KIE integration, config errors, validated
OS resource monitoring and management path overhead still pending.
