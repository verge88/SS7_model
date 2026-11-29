# v0.43 — multi-scale causal score processing

The v0.42 pilot showed that adjacent KIE and passive independent sensors did
not improve the strongest recalibrated corroborated control. Its typed
Truthful recall at zero additional CPU work was 22.5%, despite specialist
ROC-AUC near 0.9 and much lower recall at low FPR. Test whether persistence
of moderate *observable* evidence helps instead of adding instrumentation.

Freeze the v0.38 full/evidence and v0.39 adaptive models used by the
v0.42 corroborated control. No changes to attacks, reporting protocol,
topology, empirical holding-time calibration, persistence (3 windows) or
cooldown (20 windows). No independent sensor observations. Four paired
arms: original corroborated score; role-normalized instantaneous score;
maximum of role-normalized causal 10/30-window mean scores; maximum of
instantaneous and both temporal scores. 10 and 30 windows are 5/15 min.
Each mean needs a complete fresh contiguous history, resets across
nodes or freshness/time gaps. No future samples. Incomplete history
has zero temporal evidence. Other heads identical in all four arms.

Reference distributions: four archived v0.42 CAL worlds per repeat,
using only fully normal, fresh reference windows, grouped by node role
and duration. These worlds are development data, not independent test.
Empirical CDF (strict count below score plus monotone tie-breaking),
no TEST or new CAL statistics in the score transformation. This is
rank normalization, not an independence assumption or calibrated
probability of attack. One new joint cut vector per arm and repeat
from four fresh CAL worlds across nominal, weak, zero and background
conditions. CAL limits 8 raw/1 notice per day, TEST 20/2. Same held-out
observations for all arms, paired across conditions.

Five repetitions: 20 new CAL simulations, 15 new TEST simulations
(5 seeds x 3 conditions), 840 modeled hours. New seeds 92001–92305
and 93001–93005; no previous TEST reused. Nominal, zero and weak+
background tests. 280 episodes per condition. Report typed recall by
mode and role, general recall, F1, delays, budgets and paired descriptive
differences. Five-repeat exploratory comparison, no statistical
significance claim. Longer averaging can delay short events and
overlapping histories may increase false alarms. No claim that genuinely
unobservable compromise is detectable, or that performance generalizes
to real operator data.

Outputs CSV, XLSX, four plots 53–56. Reference score artifacts retained
7 days by v0.42; exact IDs are frozen in manifest. Job timeout 15 min.
