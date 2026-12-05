"""Unseen technical report-cache freeze. Offline, abstract counters only.

The reporting agent retains its last completed snapshot during a software
fault. The measurement, traffic and authenticated polling mechanisms remain
unchanged. No real protocol implementation or operational instructions.
"""
from collections import defaultdict,Counter
import numpy as np

def extend_report_schedule(topo,episodes,faults,windows,seed,episode_type,mode="full",mixed=False):
    assert mode in ("full","partial","intermittent")
    rng=np.random.default_rng(np.random.SeedSequence([seed,940001]))
    result=list(faults);occupied=defaultdict(list)
    for x in episodes+list(faults):occupied[x.node].append((x.start,x.stop))
    next_id=max(x.id for x in episodes+list(faults))+1
    for role in ("SP","STP","SCP","IGW"):
        for _ in range(2):
            length=int(rng.integers(20,36))
            choices=[(n,a) for n in topo.monitored if topo.nodes[n].role==role
                for a in range(80,windows-length-5)
                if all(a+length+2<=x or a>=b+2 for x,b in occupied[n])]
            if not choices:raise RuntimeError("report freeze placement")
            n,a=choices[int(rng.integers(len(choices)))]
            result.append(episode_type(next_id,"report_freeze",n,a,a+length,1.,"standalone" if mode=="full" else mode))
            next_id+=1;occupied[n].append((a,a+length))
    if mixed:
        # Four 12-window subepisodes within existing compromise intervals.
        # Avoid every existing technical episode, including standalone freezes.
        # Separate RNG; the eight standalone episodes are unchanged.
        r=np.random.default_rng(np.random.SeedSequence([seed,990001]))
        for role in ("SP","STP","SCP","IGW"):
            candidates=[]
            for e in episodes:
                if e.kind!="compromise" or topo.nodes[e.node].role!=role:continue
                for a in range(e.start+2,e.stop-12):
                    if all(f.node!=e.node or a+12+2<=f.start or a>=f.stop+2 for f in result):
                        candidates.append((e.node,a))
            if not candidates:raise RuntimeError("mixed report fault placement")
            n,a=candidates[int(r.integers(len(candidates)))]
            result.append(episode_type(next_id,"report_freeze",n,a,a+12,1.,mode))
            next_id+=1
    return result

class ReportCache:
    def __init__(self):
        self.last={};self.frozen=0;self.changed=0
    def publish(self,observed,frozen,partial=False):
        assert frozen<=set(observed)
        out={}
        for node,value in observed.items():
            current=Counter(value)
            if node in frozen:
                assert node in self.last
                if partial:
                    c=current.copy()
                    # Only the processor counter block retains its previous snapshot.
                    for k in set(current)|set(self.last[node]):
                        if k[0]=="proc":
                            if k in self.last[node]:c[k]=self.last[node][k]
                            else:c.pop(k,None)
                else:c=self.last[node].copy()
                self.frozen+=1;self.changed+=int(c!=current)
            else:c=current
            out[node]=c
        # The retained snapshot is copied: subsequent measurements cannot
        # mutate the cached payload. Recovery publishes the current snapshot.
        self.last={n:c.copy() for n,c in out.items()}
        return out
    def metrics(self):
        return dict(frozen_snapshots=self.frozen,changed_snapshots=self.changed)
