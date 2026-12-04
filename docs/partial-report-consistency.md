# V16: partial and intermittent reporting failure

V15 completed (47401707312, artifact 15876619532): 4/48 -> 48/48
episodes, 141/1323 -> 1098/1323 intervals, 957 extra true alerts,
zero extra normal FP; 35 false attack attributions unchanged. Overall
normal FP 518/57286; two worlds above 1%. V15 selected w=3,r=.1.
The archived V15 matched base by_head.any count accidentally used the
augmented value; base decision metrics are correct. Fix future reruns
by persisting base_generic_alarm separately.

V16 adds two opt-in synthetic report cache faults: partial holds the
processor-counter block only; intermittent holds the complete previous
report every other interval, otherwise publishes current data. Existing
full freeze unchanged. All scheduled intervals are incident exposure;
record actual retention separately, including inactive intervals in
intermittent episodes. No overlaps on the target node. Eight episodes
per world. Same seed, offered load and old episode schedule across
control, partial, intermittent; realized transport can differ.
Six fresh seeds, 18 worlds, 108 simulated hours.

Freeze V12-B, V9 and V15 selected rule. Add a causal test of at least k
suspicious adjacent pairs within w transitions, requiring repeated
processor-block observations and relative independent count variation
r, minimum count 10, valid current pair and sufficient history;
no gaps, no missing-as-zero. Warnings can persist across a valid update.
Choose first feasible of 16 prespecified candidates on original V12
CAL only, verified hashes. V15 plus new rule jointly must meet .1%
standalone and .9% union normal FPR on each CAL world. If none feasible,
keep V15 only. Neither partial nor intermittent examples used in CAL.
Compare base, V15 and V16 on identical new worlds. Three consecutive
warnings/alerts for episode detection; record scheduled and actually
retained interval metrics, unknown and false cause alarms, coverage,
per-world FPR. Preserve existing cause decisions; a warning is not
proof of technical origin. No additional feature dimensions or probes.
No full-freeze rerun in V16, no universal unknown-fault claim. Stable
processor-block values can also occur legitimately; synthetic noise
and observation trust limitations remain. No runtime overhead measured.
