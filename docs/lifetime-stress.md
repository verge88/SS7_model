# V11 frozen-model lifetime stress and V9/V10 integration

V10 run 47386761892, result 15867009230, completed: memory windows
1151/2242 -> 2073/2242; memory episodes 62/72 -> 72/72; memory FP
3 -> 4; any-alert 19389/23502 -> 20033/23502; normal FP 493/54698
-> 498/54698. Both arms 278/336 attack episodes. Two normal-world
FPR violations and two processor-fault competing-cause violations.
The upper bound 95s on benign allocation lifetime makes the >=120s
feature favorable.

V11 changes only the opt-in legitimate lifetime distribution. Standard
reproduces V10 exactly (test includes independent original RNG expression).
In long_tail the same 0.5% admitted-batch delay probability is used, but
half of delayed buffers retain 15-95s lifetime and half have 120-900s
lifetime. No schedule/label dependence. Same random numbers per admitted
batch, and same seeds for topology, background offer and episode schedule.
Different physical admission outcomes can alter subsequent events, so the
paired runs do NOT have identical realized traffic. Compare matched
background offer digest, fault schedule and exact node/window metadata.
The long_tail condition is synthetic, intentionally harder, not an
empirically estimated memory distribution. No new fault classes.

Six completely new TEST seeds, two per workload profile, each repeated
under both lifetime conditions. 12 worlds, 72 model hours. Frozen source
V8 artifact 15863566463, V10 memory/calibration 15867733052, V9 evidence/
calibration 15864100892, all pinned to source run IDs and model checksums.
Three configurations per condition: V10 base (1219), V10 lifecycle (1227),
V10 lifecycle plus V9 pooled degradation evidence. All old thresholds
unchanged. No training, CAL or test-dependent threshold selection. V9
only adds UNKNOWN to previously unalarmed intervals; no change to causal
head outputs or other diagnoses. Physical exposure is not proof of intent.
No guarantee of the 1% joint FPR on new scenarios: fixed V9 threshold was
calibrated for a different base model. Report actual overall and per-world
budgets, per-class and memory recall, unknown decisions, coverage, long
allocations and paired change. No confidence interval or significance claim
from six seed pairs. No real allocator instrumentation, external telemetry
transport accounting, or new general configuration faults. A later model
must be calibrated on new hard training/CAL worlds and tested on disjoint
worlds if this stress experiment reveals a loss of robustness.
