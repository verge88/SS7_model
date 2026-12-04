"""Independent technical incident labels for the offline SS7 simulator.

The legacy schedule and its random streams are not modified. Existing
link_failure incidents are labelled as faults, not normal negatives.
Processor faults use the very same capacity derating as compromise.
"""
import numpy as np
from collections import defaultdict

FAULTS=("link_failure","processor_fault")

def fault_schedule(topo,episodes,windows,seed,episode_type):
    rng=np.random.default_rng(np.random.SeedSequence([seed,810001]))
    faults=[x for x in episodes if x.kind=="link_failure"]
    next_id=max((x.id for x in episodes),default=-1)+1
    occupied=defaultdict(list)
    for x in episodes:occupied[x.node].append((x.start,x.stop))
    def add(kind,node,start,stop,severity,mode):
        nonlocal next_id
        faults.append(episode_type(next_id,kind,node,start,stop,severity,mode))
        occupied[node].append((start,stop))
        next_id+=1
    # Matched mechanical severity; randomize roles and placement.
    comp=[x for x in episodes if x.kind=="compromise"]
    if comp:
        for i in rng.choice(len(comp),min(6,len(comp)),replace=False):
            x=comp[int(i)]
            start=x.start+int(rng.integers(0,6))
            stop=min(x.stop,start+25)
            add("processor_fault",x.node,start,stop,x.severity,"overlap")
    for kind in ("processor_fault","link_failure"):
        for _ in range(8):
            length=int(rng.integers(25,46))
            for attempt in range(5000):
                node=int(rng.choice(topo.monitored))
                start=int(rng.integers(80,windows-length-5))
                stop=start+length
                if all(stop+2<=a or start>=b+2 for a,b in occupied[node]):
                    add(kind,node,start,stop,float(rng.choice([.08,.2,.6,1.2])),"standalone")
                    break
            else:raise RuntimeError("fault placement failed")
    for n in topo.monitored:
        spans=sorted((x.start,x.stop) for x in faults if x.node==n)
        assert all(b<=c for (_,b),(c,_) in zip(spans,spans[1:]))
    return faults
