# Paired service-continuity experiment, protocol frozen before evaluation

Offline simulation only. Run from repository root with Python 3.11 and numpy 2.3.5.
For each profile P, run PYTHONPATH=. python study_grid/series.py P i for i=0..3, then python study_grid/evaluate.py P.
Each i is a disjoint shard. CSV output in out/. No test-based retuning.

Independent seed blocks 62401–62412 CAL, 62413–62440 TEST. Full cross of
two rates, two reserve capacities, H=60/120 s, h=10/20/30 s and m=1/2.
No polling, polling only and one change for new requests. Common exogenous
requests within pairs; internal events need not use the same random draws.
One jittered arrival per spacing, onset uniform in [60,120), 2 s deadline,
2 s decision delay, 5 s actuation. The controller never receives onset, label
or scenario duration. Keep misses, premature switches and negative gains.
Nominal runs matched by rate, H=120, high reserve. No return switch.
For each policy screen on CAL: max nominal probability of a switch before
observation end <=10%, worst probability of no valid switch within 45 s
<=20%, and peak monitored average load <=10% under nominal capacities.
These are experimental budgets, not standards. Maximize worst mean Q
across the eight cells. If none pass, explicitly label unconstrained best.
Freeze before TEST. Report paired percentile bootstrap by seed, 5000 resamples.
Estimate g by ratio of mean switch gain to mean fraction remaining for each
rate and reserve at H120/h10/m1 on CAL. Test gain prediction g*f on held-out
seeds using measured time, including separate assessment on the other cells.
Fit no parameters to test. Record pre-switch spillover, early events, missed
responses and negative effects. Accuracy conditional on observed response time
is not a forecast of the detector. No claim of an operator deployment.
SS7 uses ss7lab.network.Engine, Topology and monitor.Hierarchy including
native message stages, random loss and retry. Both DT constants set per run.
Zonal KIE, report threshold >=2 procedure failures and >=5% per endpoint in
the same window. Alternate shortest-path ordering switches new traffic only.
11 kbit/s affected STP pair, 6 or 128 kbit/s for alternate pair, both directions.
Rates 12 or 16 requests/s. Nominal capacity denominator in load restored at end.
Peak is maximum per-edge KIE bits divided by nominal bit rate and full interval
from simulation time zero through stop+3, including warmup and last polls.
