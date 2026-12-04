# V6 finite memory pilot

Branched from V5 commit aa039ee49f4d8423842b09cb6f8e4af325b2ec44 while its evaluation
was still running. No V5 test results were used. Separate branch prevents old
pilot workflows from rerunning. Historical defaults remain opt-out.

Adds 12 memory leak episodes per six-hour world: eight standalone (two per
role) and four overlapping compromise; role fallback for overlap only if
necessary. Per-message retained allocations (0.006, 0.018, 0.045 MiB) build up
within finite illustrative 64/96/128 MiB memory pools. Ordinary variable cache
pressure and rare benign cache bursts are independent of labels. Transient
message buffers are released after 0.25 s; retained allocations persist until
idealized successful repair at the scheduled end of the leak. Allocation
failure causes actual simulated data-hop rejection, not a feature-only change.
External management/KIE/link probes are not gated by the data pool.

External observer samples noisy memory occupancy and allocation-rejection
fraction at 27 s in each completed 30 s interval; 5% independent missing
samples, no label/stress flag. Seven added features: availability, pressure,
rejection fraction, deviations from preceding 5/15/30-window medians, recent
5-window rejection mean. Missing observations stay missing. A paired ablation
compares 340 vs 347 features on identical worlds, 5 attack heads, 4 technical
heads, 1 generic head. Four TRAIN, two CAL, four TEST new seeds; same V4
individual joint calibration and 1% empirical CAL budgets. Physical pressure
and allocation failure metrics evaluated separately from cause attribution.
No claim of detection of intent from memory pressure. A high-pressure nonleak
window may be real resource pressure, not a false physical measurement.

Uncalibrated abstract memory model, not actual OS instrumentation. Cleanup
is idealized; overhead of external telemetry still not modeled. Full
1181-feature Hybrid HGB-KIE integration remains pending. Model comparison
cannot establish field diagnostic accuracy. No real protocol attack traffic.
