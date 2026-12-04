# V13: independent edge reachability evidence

V12 completed (47393128882, artifact 15873966800). In long_tail
condition, frozen/recalibrated/retrained joint normal FPR was
1072/59675, 511/59675, 573/59675; recall 21180/23965, 20001/23965,
21068/23965. Retrained memory channel 72/72 episodes, 2 FP vs 306
frozen. Two retrained TEST worlds still exceed 1% normal FPR. Link
cause classifier 57/82 episodes in both regimes, even with zero
link-head false alerts. Technical processor attribution 2/84
long_tail, while separate exposure evidence detects 84/84.
Do not equate physical evidence with correct cause attribution.

V13 retains frozen V12-B all models/thresholds and frozen V9 evidence
(pinned artifact IDs, verify model file digests). No training or
threshold selection. Six new six-hour worlds, one each workload x
lifetime combination, no previous held-out data reused. Same 1227
features; optional persistence of directional probe observations
does not change simulation or feature calculations.

Edge decision: sufficiently observed (at least two sent per direction)
and zero successful probes both directions => unreachable evidence.
At least one successful probe each direction => demonstrated reachability.
Otherwise unknown (including partial directional evidence). Confirmed
unreachable evidence requires current down plus another down in preceding
two contiguous windows. No continuation of confirmed status on unknown
current window; no operational alarm latch or cooldown. Causal prefix,
label independence and gap tests. No claim that edge is physically
broken or intent is identified. Existing cause decisions are unchanged.

Evaluate ordinary observations and independent burst masking (1.5%
start probability per eligible edge-window, length 3-8 windows,
both directions missing). Extra masking is applied ONLY to saved
edge-channel observations, not underlying probe transmissions, V12
features or other sensors. This tests uncertainty handling in the
new channel, not whole-detector resilience. Report unknown explicitly
and count missed failed windows in unconditional recall. Compare
scheduled target-node episode recall with physical-edge evidence
for its affected edge, and separately count unique contiguous
failed edge episodes. The HGB criterion is three consecutive windows
and the physical confirmation two of three; not identical operating
points. Do not assign both endpoints a technical-cause label. Physical
reachability is a different estimand than cause classification.
Record edge-level FPR, coverage, delay from first labeled interval
(index difference, not total online latency), probe bytes/utilization.
No additional probes or feature dimensions; external telemetry
and observer implementation cost still not fully accounted for.
No promise of test FPR adherence for the unchanged V12 model.
No new configuration failure mechanism or real protocol traffic.
