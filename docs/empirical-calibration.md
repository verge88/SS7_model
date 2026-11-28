# v0.37 — partial calibration against published empirical characteristics

Sources: V. A. Bolotin, Modeling Call Holding Time Distributions for CCS
Network Design and Performance Analysis, IEEE JSAC 12(3), 1994, Table I,
https://www.cse.iitb.ac.in/~varsha/allpapers/network-misc/callHoldingTimes.pdf .
The tabulated 148-s mean residential completed-call sample is the calibration
reference. CDF at 3, 10, 30, 120, 300, 1800 seconds and mean 148 s enter the
objective; 5, 20, 60 and 3600 s CDF knots are withheld. These are rounded
published aggregate values, not individual records. A second empirical
one-hour sample with mean 315 s in the same table is an unfitted cross-sample
check, not assumed to describe the same population. The lognormal mixture
family is motivated by Bolotin. Optimize squared CDF errors plus weighted
log-mean error using deterministic differential evolution. Preserve the
original model's clipped single-lognormal as comparison.

D. E. Duffy et al., Statistical Analysis of CCSN/SS7 Traffic Data from
Working CCS Subnetworks, 1994,
https://www.apparent-wind.com/mbr/papers/jsac.pdf , Table 1: historical
busiest-hour access-link load examples 32%, 7%, 14%, 6%. Use as contextual
reference only; no forced equality to heterogeneous links. Their measured
long-range dependence and heavy-tail estimates are not targets in this
experiment (different observation granularity and incomplete raw data).
Guo et al. 2023 doi:10.3390/info14090509 describes real operator measurements
but does not provide suitable synchronized per-node raw KIE and CPU data.
Do not treat its simulated dataset or Wireshark sample traces as real
operator traffic. The calibrated parameter here is completed-call holding
time only, not the entire SS7 workload, message sizes or attack process.

Ten disjoint benign paired simulation seeds 72001–72010, original vs calibrated:
compare batch-weighted sampled holding lags, CDF errors at fit and withheld
knots, error on other empirical sample, mean holding time, directed SP–STP
peak hourly data utilization and KIE delivery. This is a simulator output
verification and limited empirical summary check; it is not raw-trace
validation. Batch lag is an approximation shared by calls in a batch;
long lags may extend beyond the observation horizon. Use draws at answer
stage, not truncated completed-call durations.

Repeat the full 16-arm benchmark on new seeds 70001–71710, 10 repeats,
8 TRAIN + 1 STACK + 8 CAL + 1 TEST per repeat. Existing 30-s KIE hierarchy,
attack classes, topology generator, learning settings, sampling, thresholds,
persistence and budgets remain unchanged. Models and thresholds refitted
using only their assigned TRAIN/STACK/CAL. 180 nominal worlds, 4320 hours,
560 expected test episodes. Validation adds 20 benign worlds (480 hours).
Sensitivity adds 30 paired test worlds (720 hours), keeping schedules and
offered normal traffic digest fixed. For the two HGB configurations freeze
nominal weights and cuts; reduce synthetic attack-associated extra processing
to 25% or 0%, or add independent background processor work to every node
using a prespecified label-free lognormal plus rare bursts. These are
uncalibrated sensitivity scenarios, not measurements of real compromise.
No label leakage, no new attack mechanism, no parameter adjustment on TEST.

Output: original 20 publication figures in 3 formats; figures 29–32 use
the same print module: empirical CDF, paired validation error, sensitivity
recall and budget. Excel/CSV summaries and per-seed metrics. Distinguish
historical empirical fit, independent simulation verification, cross-sample
reference check, and real detector validation (not available). Overall
wall time may be substantial; individual jobs have a 15-minute timeout.
