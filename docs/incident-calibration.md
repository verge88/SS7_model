# V4: constrained channel threshold allocation

V3 run 47359074177, artifact 15854911131: specialized head model detects
11924/13684 abnormal windows with 502/42076 normal false alerts, but
thresholds for DoS, compromise and processor fault exceeded 1. Attack
episode detection 96/224, correct SMS/location/IRSF 32/32 each; DoS and
compromise 0. Shared score offsets across differently distributed HGB
scores suppress otherwise useful channels. This does not establish that
a different calibration can recover full recall under strict budgets.

Freeze the V3 specialized models, 337 features and original thresholds.
Reuse only original CAL worlds 83101 and 83102 (pinned artifact IDs);
no previous test data used for fitting or calibration. New test worlds
84201-84204, six hours each. Calibration job receives no new test artifacts.
Model file SHA256 recorded and compared before evaluation. V3 model artifact
also contains old predictions; calibration reads only models.joblib.

Candidate cuts come from CAL negative quantiles at predefined budgets
between 0 and 1 percent, old cuts clipped to 1, plus the disabled cut 1.
Exact union constraints, evaluated for each CAL world, match V3:
all alerts on normal windows <=1%, union attack alerts in each attack
negative stratum (fault-only and neither) <=1%, individual technical
head false alerts in each negative stratum (with/without attack) <=1%.
No guarantee on TEST. Cause-class mixups are reported, not constrained
by the attack-union budget. Deterministic coordinate search with multiple
starts/orders optimizes 0.75*macro class utility + 0.25*any-alert recall.
Class utility is 0.6*correct-head three-consecutive-window episode recall
+ 0.4*window recall, equally weighted across five attack and two fault
classes. This is a finite heuristic, not a proof of global optimum.
Threshold 1 is explicitly allowed to disable a head when justified;
no arbitrary threshold above 1. HGB scores are not calibrated probabilities.
Compare old frozen V3 thresholds and V4 allocation on the same fresh
test scores. Unknown cause state, separate physical measurements, and
existing fault scenarios unchanged. The V4 result tests threshold allocation,
not a new classifier or new physical evidence. Test budgets may be violated.
Full Hybrid HGB-KIE integration and new fault mechanisms remain pending.
