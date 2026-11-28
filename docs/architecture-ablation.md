# Expanded architecture ablation, v0.36

Primary question: distinguish the organizational architecture from availability of
observations and classifier specialization. This is a paired retrospective
ablation of the completed v0.34 experiment, not a new independent validation.
For each of 10 repetitions reuse its 8 TRAIN, 8 CAL and 1 TEST seed/profile
combinations (170 distinct base scenarios, 4080 modeled hours per architecture).
The original hierarchy's model metrics and raw observations are taken directly
from the archived run 46166958063. Simulate two additional architectures from
the same seeds, 340 additional 24-hour simulations (8160 hours). Verify exact
episode schedule, node/window truth metadata, and offered benign background
digest for every architecture/world. Service delivery may change because
monitoring traffic changes shared FIFO capacity and stochastic link events.
No new attack mechanism or protocol payload is introduced.

## Seven evaluated configurations

1. Hybrid HGB-KIE: archived full hierarchy.
2. Hybrid HGB-KIE Flat: one STP acts as direct collector for all monitored
   nodes; the collector's own exchange is zero-hop. No zonal intermediate
   collectors. Retain the report format, authentication, 30-s poll cadence,
   final fixed management handoff, processing telemetry, adjacency and
   logical-zone feature availability. The collector zone rotates between
   repetitions, stays fixed within one repetition.
3. Hybrid HGB-KIE No Peer: original hierarchical traffic unchanged; remove
   peer_, zone_ and *_peerdelta features. Reuse v0.34's already-trained
   no-peer HGB and its identical role specialists (explicit subset check);
   jointly recalibrate their thresholds on the 8 CAL worlds.
4. Hybrid HGB Local: no KIE requests, replies or management forwarding.
   Each node sees only its own measured/claimed counters and causal local
   transforms. Same processing telemetry, role specialization and model
   settings; no cross-node aggregation. The local detector is assumed intact,
   including on a compromised node; its input is subject to the same simulated
   report distortion as the other arms. Internal reported_* names and dummy
   freshness flags only adapt the existing causal feature code; KIE fields
   are excluded and actual KIE metadata restored. Role specialist is not
   gated by a nonexistent KIE delivery.
5. Hybrid HGB Local No Processor: same local observations with all direct
   processor telemetry fields removed; underlying physical processing
   degradation is retained.
6. HGB Local: only the local multiclass channel from configuration 4,
   independently calibrated; no role-specific classifier.
7. HGB + KIE: archived original full-feature multiclass HGB, no specialist.

Each new classifier uses the same v0.34 HGB hyperparameters, per-world sampling
(all attack rows and 2500 normal rows), weighting, TRAIN-only median imputation,
and 8 independent CAL worlds. Threshold search and decision confirmation
remain unchanged (3 consecutive windows, 20-window cooldown; CAL daily limits
12/1.5; operational 20/2). No tuning on TEST. Same 560 test episodes for
all seven arms. Retain both episode detection and window-level metrics, type
recognition, attack and compromise-mode recall, detection delay, false-alert
budgets. Paired Wilcoxon tests and Holm correction within each metric family,
paired bootstrap CI. Main contrasts: full–flat, full–no peer, full–local,
local–local no processor, local–local HGB, full–HGB+KIE.

Transport statistics on the ten paired TEST worlds include delivered
reports, RTT, KIE bytes per traversed link, maximum link utilization,
management bytes, and maximum successful report count handled by one
collector. Report count is not actual CPU load or proof of scalability.
The flat architecture deliberately preserves access to cross-node evidence;
it need not be inferior. The local baseline assumes intact detector software.
Physical topology, workload families, processing-surrogate assumptions,
and the fixed management handoff remain simplified. No claim of robustness
to coordinated compromise or operator-data validation.

## Outputs
architecture_ablation.xlsx, table_mean_std.csv, mean_std_numeric.csv,
all_seed_metrics.csv, all_seed_episodes.csv, significance.csv,
transport_per_run.csv, transport_mean_std.csv. Figures 24–28 in PNG 600 dpi,
PDF and SVG generated through plot_ss7_print.py. Update the scientific article
only after successful aggregation; no preliminary or hypothetical metrics.
