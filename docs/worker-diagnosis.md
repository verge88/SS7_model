# V5: process unavailability and watchdog evidence
V4 frozen-model study 47362247518 artifact 15855112188: attack episodes
96/224 -> 191/224, joint normal FPR 407/40381 -> 334/40381; processor
fault episodes 16/56, link 37/56. One fresh test world's normal FPR
exceeded 1%, and several competing-cause strata exceeded their budgets.
No universal cause-identification claim.

V5 opt-in adds 12 worker outage episodes per world (8 standalone, two
per role; 4 overlaps with existing non-compromise attack classes).
Worker gate blocks actual simulated data forwarding at the sender and
data acceptance at the receiving hop; KIE and direct link probes use
separate management/link paths. Scheduled recurring outage occupies
35%, 65% or 100% of each 30 s fault interval, random phase. Short
maintenance interruptions (1-5 s) are benign competing negatives.
This is a coarse process-unavailability surrogate, not a real OS crash,
restart, memory leak or hardware diagnosis. Existing processor derating
and link failure mechanisms unchanged; default simulation unaffected.

Three local watchdog observations per window sample the same process
availability gate, independent 5% missing samples; no scenario label
or direct episode flag in feature vectors. Assumed trusted separate
observer and delivery, not a deployed protocol. Direct watchdog
alarm requires at least two observations and <50% success; assessed
separately, not automatically a technical-cause label. Three new
features: coverage, success, recent five-window mean failure.
Compare 337 vs 340 features on exactly the same new simulated worlds
(4 TRAIN, 2 CAL, 4 TEST, six hours each); 5 attack heads, 3 technical
heads, general incident head. V4 allocation generalized to third fault
class, same 1% empirical CAL constraints; no guarantee on fresh TEST.
Macro utility now averages eight cause classes. No old held-out data
used. No claim that watchdog status determines intent. Overhead of
watchdog management telemetry not counted, memory leak and true process
restart dynamics remain pending. Full 1181-feature Hybrid HGB-KIE
integration remains pending.
