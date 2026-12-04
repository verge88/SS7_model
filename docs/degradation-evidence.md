# V9: processing degradation evidence, separate from cause

V8 completed on six test worlds: full health hybrid detects 20386/24026
abnormal windows, 361/59614 normal false alerts, 294/336 attack episodes;
processor fault 3/84 episodes, 23/2585 windows. The KIE-only hybrid detects
15837/24026 abnormal windows, 610/59614 normal false alerts, 282/336 attack
episodes. Health hybrid and health main both detect 294 attack episodes;
specialist provides no additional episode recall in this experiment.
All empirical constraints held in health hybrid TEST, not a population
guarantee. V8 model artifact 15863566463; aggregate 15863023788.

V9 freezes V8 health hybrid (all 11 models and thresholds). A separate
physical-evidence head targets scheduled exposure to the common processing
capacity derating (compromise OR processor_fault). It cannot assert actual
severity, cause, or intent. Train on the same V8 TRAIN sample, with external
observations of processed-message count, busy time per message, queue time
per message and their two causal deltas. Compare pooled HGB with role
indicators (9 features) vs four role-specific HGBs (5 each). Only valid
current external processor observations with positive count and finite
busy/queue are scored; unavailable score is -1, not evidence of normal.
No additional simulation telemetry or labels as model inputs.

Calibration uses exact original TRAIN/CAL artifact IDs and verifies
their extracted SHA256 against source V8 summary. Verify frozen CAL
primary confusion; choose each added channel cut separately so union
with unchanged V8 alarms satisfies <=1% normal FPR per CAL world.
Additionally require <=1% standalone exposure false alarms per CAL
world in nonexposure strata with/without other incident. This may leave
no useful threshold, which is an important negative result. Do not
change any frozen cause alarm. If physical evidence fires and no
existing alarm, output generic UNKNOWN rather than a new attack/fault
attribution. Existing decisions preserved. Report physical-channel
episode recall for scheduled compromise and processor fault separately,
coverage and missed measurements, residual cause confusion, additional
unknown alarms and joint normal FPR. Old V8 cause union is comparator
for exposure (not same inference task), with all models fixed.

Six fresh 6-hour TEST worlds (two each moderate/busy/peak). No test data
in calibration job. Same unchanged V8 mechanism and 1219 features;
generation now accepts explicit profile parameter. Both variants use
same fresh worlds, same frozen cause outputs. No selection on new TEST.
Model/checksum files retained separately. No proof of causal
identifiability, no new fault class or telemetry transport, not real
equipment. Threshold may exceed budget on new test worlds. Memory
lifetime and generic config errors remain open. No real protocol traffic.
