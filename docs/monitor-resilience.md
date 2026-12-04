# V10: resilience to unavailable independent monitoring

V9 frozen health hybrid plus pooled independent processor evidence:
143/144 compromise and 84/84 scheduled processor-fault episodes showed
physical degradation evidence; evidence TP 5940/7983, FP 15/70217.
Generic incident detection 19997/23832 windows, normal false alerts
428/54368. The standalone physical channel does not establish cause.
V9 result artifact 15865005622. V9 pooled arm chosen from completed V9;
V10 test seeds are new and disjoint. V8 KIE-only model is a pre-existing
frozen fallback, not retrained on V9/V10. No threshold adjustment.

Six new six-hour worlds, two each moderate/busy/peak. Pair identical
observations with independent external telemetry gaps: two full-network
and two randomly selected half-node 30-window blackouts per world.
This is an offline observation-layer missingness intervention, NOT a
simulated failure of the actual transport. The 1181 KIE features and
ground truth remain identical; only 38 external health features affected.
Recompute nine causal external history transforms for the blackout and
recovery region; no lost values in recovered history. Use explicit
availability flags and keep known topology count. No episode-based
placement or selection. Existing natural KIE loss retained.

Compare clean V9, unchanged V9 under missing telemetry, fixed KIE-only
hybrid, and a conservative fallback policy. If no external source has
coverage, switch to frozen KIE-only hybrid if a fresh authenticated
report exists; if neither fresh KIE nor external evidence exists, output
separate monitoring-insufficient state (5), not normal and not an
incident alarm. Partial source loss outside all-source blackout is not
addressed by the policy. Keep all incident windows in denominators
(including insufficient monitoring), report abstention separately,
normal FPR and competing-cause errors, per-world and blackout strata,
joint 4x6 confusion and episode detection. No guarantee that the
previous calibration budget holds under this distribution shift.
Results remain synthetic; management-plane authentication/transport
implementation, simultaneous deliberate manipulation, and field
validation remain outside this experiment.
