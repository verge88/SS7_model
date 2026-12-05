# V17: bounded report warning and selective compromise attribution

V16 finished (47403291479, artifact 15878167161). Partial: 48/48
episodes, 1063/1304 windows, +99 normal FP. Intermittent: 47/48
episodes, 799/1304 windows, +39 normal FP. Control +0 FP. Additional
normal alarms may be post-episode history; do not assume without
checking. Retrospective job uses archived predictions to count
extra normal FP within five intervals after a novel episode vs outside.

V17 keeps all V12-B/V9 weights/cuts and V15/V16 rule parameters fixed.
The V16 block warning now additionally requires a suspicious pair at
current or preceding interval. This is a strict subset of V16 warnings;
V15 full-report rule unchanged. Recheck original six CAL worlds and
pinned V16 calibration (no new candidate selection or novel training).
It should reduce persistence after report update, but may lose episode
recall, especially with missing observations. Cannot guarantee TEST FPR.
 
Compare V16, bounded report warning, and bounded warning with selective
compromise attribution. If compromise head positive and report warning
positive, do not assert compromise as a definite class; retain raw alarm
and mark it withheld. Keep other attack/fault heads, and all incident
alarms, even if attribution becomes unknown. This is a conservative
decision policy, not evidence that the underlying compromise is absent.
A true compromise can coexist with inconsistent reports; count true
compromise windows/episodes lost separately. Physical degradation
evidence does not establish intent and is not a veto.

Six fresh seeds 97201..97206, 3 paired conditions (control, partial,
intermittent), 18 runs, 108 simulated hours. Same simulator and 1227
features. No change to full-report rule or prior results. Verify matched
offered workload, old schedules, metadata, model and calibration digests.
Compare common three-consecutive-window episode criterion, full joint
matrix, per-class recall, normal FPR, extra warnings after recovery,
unknown decisions and false/true compromise withholding. V16 old data
audit is descriptive only; no selection on fresh TEST. No universal
root-cause or OOD identification, real hardware or measured overhead.
