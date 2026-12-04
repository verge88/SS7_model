# Independent health evidence pilot

Pilot v1 run 47355125016, artifact 15851144824, completed. Test attack-only
baseline 4671/5176 positive windows, 112/112 episodes; competing-cause attack
head 3593/5176, 99/112 episodes. False attack alerts in fault-only windows
370/1668 vs 24/1668. Link head 674/1162, 19/29 episodes. Processor head
124/804, 6/28 episodes. Joint both 8/298. These are exploratory findings.

V2 uses new independent seeds (4 TRAIN, 2 CAL, 4 TEST, each six hours).
A paired feature ablation compares the same simulated worlds with and without
external observations. No old TEST data reused. Three one-hop 64-byte probes
per direction per 30s interval traverse the actual simulator FIFO; retries
and failures are accounted for. 2% independent direction/window missing
observer schedule and 5% independent node/window missing process observations
are assumed, not estimated from field data. Per-edge rule: both directions
available (>=2 probes each) and zero successful probes in each. Edge truth is
for evaluation only; node fault label is still scheduled target and may not
represent all affected endpoints. Independent process observer reads noisy
generic counters before report masking; no direct access to stress or episode
state for features. This assumes trusted external process instrumentation and
management transport. It is not hardware attestation. Link reachability does
not prove technical intent. Shared physical degradation cannot identify
intent; overlap still uses max stress. Additional generic HGB detects union
of incidents, producing unknown if no specific channel confirms a cause.
Decision table uses primary window scores; three-window episode confirmation
reported separately for specific channels. Thresholds frozen on CAL only,
1% per head per calibration stratum, no joint guarantee. Probe traffic
changes engine scheduling/RNG; both ablation arms use the same probe worlds,
so this isolates feature availability, not overhead impact on data quality.
Probe bytes/utilization counted; external health management telemetry bytes
not yet included. No new fault classes in V2; no real SS7 protocol messages.
