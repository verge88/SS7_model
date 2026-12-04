# V15: independent report-content consistency evidence

V14 (47400095875, artifact 15877226624) completed. Frozen detector detected
2/48 novel report-cache failure episodes, 71/1306 windows, including 28
false attack classifications and 43 unspecified alarms; 1235 missed.
All novel windows carried fresh KIE. Matched control 5/1306 generic
alarms, no episodes. This negative result motivates a new observation
invariant rather than retraining the known-cause classifier.

V15 retains V12-B and V9 model weights and thresholds. Reuse 16 already
available aggregate report fields (12 directional service counts, drop,
processed messages, busy and queue time; exact stored feature equality)
and independent log(1+processed count) observations. A candidate requires
w consecutive fresh, valid KIE with the same selected report fields,
independent processor count available throughout, minimum count 10
in each interval, and relative variation in 1+count at least r.
The equality is of aggregate observed features, not raw payload hashes.
No future or labels in decision. Missing observations or gaps invalidate
the corresponding history. Positive means report-content inconsistency
evidence, not proof of stale cache or its cause.

Choose first feasible from a predeclared order (w=3,4,5,6; r=.10,.20,.35,.50),
using the six pinned original V12 CAL artifacts only, verified against
their original SHA256 manifests and V12 primary confusion. No novel
fault or V14 TEST rows used. Each CAL world must have standalone
normal FPR <=.1% and combined normal FPR <=.9%; if none meets them,
disable the channel. This budget is empirical, not a population guarantee.
Do not treat known attacks or faults as definitive negatives for
content inconsistency. Report their warning counts. No fitting of HGB.
The rule family is motivated by V14, so this is validation on new data
of a now-known mechanism, NOT a second unbiased unknown-family test.

Six fresh TEST seeds paired with control/report_freeze, three workload
profiles and two lifetime profiles, 12 runs x 6h =72h. Check background
digest, schedule, metadata and source model checksums. Same 1227 model
features. New warning only creates unknown-cause alert on previously
unalarmed windows; retains existing causal diagnoses (even when
potentially wrong), exposes conflicts with old attack/fault heads.
Report matched interval and episode metrics, observation availability,
three consecutive warnings criterion, old vs new overall FPR, and
test per-world normal budget counts. The new channel uses existing
observations; additional computation/transport cost is not measured.
Exact repeated aggregate contents is an intentionally favorable
synthetic case. Partial/intermittent freezes, legitimate stable
workloads, contaminated observers and real equipment remain future
validation. Not a generic unknown-fault detector. No real protocol
attack traffic or implementation instructions.
