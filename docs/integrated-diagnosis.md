# V19: integrated simultaneous incident validation

V18 succeeded (47503243641, artifact 15925502088): 1/48 ->45/48
episodes, 21/1361 ->843/1361 intervals; 822 added true alarms, zero
extra normal FP. Sampled policy channel 835/1361, 62 unavailable,
464 sampled agreement despite fault. 72975 unexpected rejected
messages (simulated hop admission counts). No real configuration.

V19 combines all existing node-level channels on the same worlds:
frozen V12-B with V9 exposure evidence, V17 bounded report warning,
V18 service policy audit. V13 reachability evidence is evaluated
separately at edge granularity; no artificial assignment of an
undirected link failure to both endpoints. No new training or tuning.

Six fresh paired seeds, 12 six-hour worlds, 72h. Both conditions
include authorized service maintenance. Combined condition adds
8 standalone partial report freezes, 4 partial report freezes
fully contained in existing compromise episodes (one per node
role, 12 intervals each), and 8 standalone service configuration
errors per world. Existing five technical families retained.
No two technical episodes overlap on one node; other nodes can
have simultaneous incidents. Preserve old attack schedule and
offered background digest; realized traffic may differ. The
mixed group is an intentional stress test of V17 selective diagnosis.
Compare base, full integrated warnings with raw cause attribution,
and integrated warnings with V17 selective compromise abstention.
Abstention is not proof of no attack. Record true compromise losses,
false attribution, any alerts, joint confusion and per-world
constraints. Matched mixed subepisode recall uses three consecutive
alarms inside the 12-window overlap, not entire compromise recall.
Three new groups total 48+24+48=120 added episodes. Frozen model
1227 features; no new HGB inputs. Timing is single-run wall-clock
batch inference including model loading and scoring vs rule
evaluation and edge processing; not real-time latency or complete
overhead accounting. KIE and probe wire bytes from simulator;
external observer transport remains unmodeled. No claim of
universal unknown-fault detection or real SS7 implementation.
