# V7: abstract forwarding-policy omissions

V6 completed on frozen worlds, run 47369076747 artifact 15857658947:
memory leak episode detection 14/48 -> 21/48, attack union 168/224 -> 188/224,
any alert 12325/15444 -> 12387/15444, normal FP 376/39636 -> 394/39636.
Weak memory leak attribution remains unresolved. Pressure >=90% occurred
in 379/1521 scheduled leak windows and 784 nonleak windows; pressure alone
cannot identify a leak. Some per-world test budgets were exceeded.

V7 adds an opt-in abstract local route table for STP/IGW. Eight route-fault
episodes per world: six standalone (four STP, two IGW) and two overlapping
compromise. One or two of three abstract destination zones lose their local
forwarding entry. The actual simulated data hop is rejected when an entry is
absent; existing physical link, worker and memory models are retained.
This is a route-lookup rejection surrogate, not a full MTP3 routing-table
implementation, not a route poisoning experiment. Existing KIE management
and direct link probes bypass the data forwarding policy. The approved
maintenance policy may intentionally withdraw an entry, causing similar
data rejection but no desired/installed discrepancy. Expected and installed
state are separate within the simulator, with assumed trusted current policy.

Observer samples two of three zone groups per 30s window, each with 5%
independent missing probability, and separately reads cumulative in-window
route lookup/rejection counters with 5% missing. Audit sampled at 27.5s, before
the next epoch. Features never read episode labels: six instantaneous
quantities (audit coverage, mismatch proportion, authorized withdrawal
proportion, stats validity, log lookup count, rejection ratio) plus two
five-window causal means. No real addresses or protocol operations.
Nonrouting nodes have unavailable audit/counter values, not false matches.
Direct mismatch is evaluated against scheduled route faults separately from
cause inference. It cannot establish accidental versus malicious intent.

Two paired arms (347 vs 355 features), five attack heads, five technical
heads and one generic head. Four TRAIN, two CAL, four TEST new 6h seeds.
Same HGB and V4 allocation with empirical 1% CAL budgets. No guarantee
on test. Parallel 45-minute arm jobs and checked aggregation are reused
after V6 timeout. Input SHA256 manifests and common output rows must match.
Existing tests of old mechanisms retained. Physical parameters, policy
trust, observation errors and separate management transport are synthetic
assumptions; external telemetry bandwidth is not yet included. Generic
configuration faults beyond missing forwarding entries and full original
1181-feature Hybrid HGB-KIE integration remain pending.
