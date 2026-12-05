# V18: independent service configuration audit

V17 completed (47501590803, result 15924378567). On fresh paired TEST,
post-recovery excess normal alarms partial 97->35, intermittent 32->11;
partial 48/48 retained, intermittent 48->46/48. Selective compromise
attribution withheld eight false positive windows across fault conditions,
zero true compromise windows, but no same-node report-failure/compromise
overlap. Retrospective V16 audit (15925096309) confirmed all 138 excess
normal alarms occurred within five windows after scheduled recovery.
Three V17 worlds exceed 1% pooled normal FPR in each condition; no claim
of universal robustness or accurate root cause.

V18 adds abstract service admission configuration, separate from the
existing zone route table. Six symbolic service categories, local sender
hop checks on data only, before memory admission, actual drops and
timeouts. Authorized maintenance disables one category in both desired
and installed policy. New technical error omits one or two categories
from installed policy only. The new mechanism is opt-in. Eight
standalone episodes per world, two per role, no same-node overlap
with existing scheduled events. No actual SS7 protocol configuration.

Independent audit samples three of six entries at 27.75 s in each
30-second epoch; 5% entire snapshot missing, 5% per sampled entry
missing. Compare only observed installed and desired entries. No
label or unobserved entry in decision; 0=unavailable, 1=sampled agreement,
2=mismatch. Agreement on sampled entries does not prove complete
validity. Any mismatch gives a report of policy inconsistency, not
proof of technical origin. Authorized synchronized maintenance is
a negative comparison, not a model of asynchronous rollout. Trust
and timely access to desired state assumed, no noisy readback or
compromised observer. Synthetic favorable assumptions explicitly stated.

Freeze V12-B/V9 and V17 report rules/abstention, verify model and
calibration manifests. No training or calibration. New fault absent
from original training. Both control and fault worlds have service
policy with authorized maintenance. Six new matched seed pairs,
three load profiles and two lifetime profiles, 12 x 6h=72 hours.
No report freeze in these worlds. Verify matched offered workload,
old schedules and metadata; actual traffic can differ. The classifier
keeps 1227 features; audit kept separately, never used in HGB.
Compare base and augmented detector. New audit warning adds UNKNOWN
only on previously unalarmed intervals, no change to cause decisions.
Record physical mismatch recall, missing and sampled agreement on fault,
three-consecutive-window episode detection, known-class false
attribution, authorized observations, actual rejected batches (counts
are message counts), joint FPR and per-world metrics. No claim of
universal config detection, root cause or hardware validation.
V13 edge channel remains separate, not included in node alarm union.
External audit transport and computational costs still unmeasured.
