# V3: physical observations and inferred incident causes

V2 completed: run 47357220072, artifact 15852493966. KIE only vs KIE+health:
attack windows 6044/10189 vs 7225/10189; attack episodes 181/224 vs 191/224;
any-alert 11140/13423 vs 11777/13423; normal FP 518/40977 vs 572/40977.
Processor fault recall remains low: 200/1726 vs 185/1726. Direct edge
reachability: 2020/2095 failed edge windows, 0 FP; 75 failed windows have
insufficient probes. The shared processor stress mechanism cannot establish
intent. Edge endpoint attribution and scheduled target attribution differ.

V3 predefines new disjoint seeds (4 TRAIN, 2 CAL, 4 TEST, 6h each) and three
paired configurations: 327-feature aggregate model, 337-feature aggregate
model, 337-feature five attack-specific heads. All arms use the SAME joint
CAL budget: <=1% of negative windows per calibration world for any alert,
and <=1% union attack alerts in each attack-negative stratum (with/without
technical fault). Calibration uses strict empirical cuts plus nonnegative
shared score-margin offsets. No claim of guaranteed test FPR. Old V2 uses
different budget, so compare only V3 paired arms for effects.

Ten added features: five edge summaries derived only from probe availability
and outcomes; five differences between external and fresh KIE processing
counts/rates/totals. Evaluation-only edge truth is excluded. External
measurements are noisy readings of simulated counters, not independent
hardware attestation. Missing observations remain missing. Physical edge
reachability output and role-specific busy-time-per-message evidence are
separate from inferred causes. The processing evidence target is scheduled
exposure to a common capacity derating (compromise OR processor_fault),
not a verified fault origin or measurement of actual degradation. Its
thresholds are calibrated on nonexposure windows, without test tuning.
Node cause output retains unknown when generic detector fires without a
cause head. No hard veto of attack alerts by fault evidence. Three-window
episode confirmation is reported separately from primary decisions; no
cooldown in this pilot. Aggregate attack episode detection is based on
three consecutive union positives; class-specific detection requires
three consecutive correct-class positives. New fault classes and the full
1181-feature hybrid remain future work. No real protocol attack traffic.
