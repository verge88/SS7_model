# V10: sampled memory allocation lifecycle

V9 run 47380905403 artifact 15865005622 completed. Pooled evidence
detected 5940/7983 scheduled processor-derating windows versus
4392/7983 V8 cause union; 143/144 compromise and 84/84 technical
degradation episodes. Role models 2604/7983. Extra unknown alarms
30, 26 true incident, 4 normal. Causal labels unchanged; V9 is
physical-exposure evidence, not a cause classifier. Two test-world
joint normal FPR violations remain.

V10 instruments the existing memory-pool mechanism using sampled
anonymous allocation tokens (10% of admitted batches). Allocate and
free callbacks track sampled live amount, partial releases and age.
At repair the physical pool frees remaining sampled retained amounts;
the observer sees only allocation/free events, not the fault schedule,
retained variable or severity. Assert sampled allocation/free balance.
Introduce legitimate delayed frees (0.5% of admitted batches,
15-95 seconds) as competing observations, affecting the simulated
memory pool. These parameters are synthetic; the underlying leak
schedule, capacity and idealized repair remain unchanged. Old defaults
unchanged. No real allocator or protocol instrumentation.

Five current features: validity, sampled live/capacity, sampled amount
aged >=60 s and >=120 s relative to capacity, log live token count.
Three causal rolling means (60s age bucket over five intervals,
120s bucket over five and fifteen). Measurement noise/rounding and
10% additional missing snapshots when ordinary memory sample is
available. Missing remains missing. Do not equate older allocations
with malicious intent or prove a leak. This particular synthetic
benign delay distribution has no legitimate buffer longer than 95 s,
so the 120s bucket is especially favorable; realism must be challenged
later with longer benign lifetimes and different retention mechanisms.
No transport or instrumentation runtime overhead modeled.

Paired 1219 vs 1227 feature memory heads trained on identical fresh
six training worlds. Keep all other V8 model scores frozen; jointly
recalibrate every threshold separately for each arm on three fresh
CAL worlds. Six independent TEST worlds, two per workload profile;
90h total. Compare memory-specific recall, other causes, joint FPR,
coverage and sampled allocation balance. New calibration separate
from test evaluation; pinned V8 model artifact, checksum verification.
V9 physical channel not included in this ablation to isolate memory
features. No guarantee of improved results or test budget adherence.
General configuration faults and out-of-distribution causes remain
unimplemented. No real protocol attack traffic.
