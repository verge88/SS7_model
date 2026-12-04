"""Abstract local forwarding-policy omissions in an offline simulator.

No protocol addresses, real routing configuration or operational procedures.
A missing local zone entry causes an actual simulated data-hop rejection.
The independent desired-policy source and its timely availability are assumptions.
"""
from collections import defaultdict
import numpy as np

def extend_route_schedule(topo,episodes,faults,windows,seed,episode_type):
    rng=np.random.default_rng(np.random.SeedSequence([seed,870001]))
    result=list(faults);occupied=defaultdict(list)
    for x in episodes+list(faults):occupied[x.node].append((x.start,x.stop))
    next_id=max(x.id for x in episodes+list(faults))+1
    roles=("STP","IGW")
    def add(n,a,b,mode):
        nonlocal next_id
        result.append(episode_type(next_id,"route_fault",n,a,b,float(rng.choice([1.,2.])),mode))
        occupied[n].append((a,b));next_id+=1
    for _ in range(2):
        candidates=[x for x in episodes if x.kind=="compromise" and topo.nodes[x.node].role in roles
            and not any(x.node==f.node and x.start<f.stop and f.start<x.stop for f in result)]
        if not candidates:raise RuntimeError("no compatible route overlap")
        x=candidates[int(rng.integers(len(candidates)))]
        add(x.node,x.start,min(x.start+25,x.stop),"overlap")
    for role,number in (("STP",4),("IGW",2)):
        for _ in range(number):
            length=int(rng.integers(20,36))
            choices=[(n,a) for n in topo.monitored if topo.nodes[n].role==role
                for a in range(80,windows-length-5)
                if all(a+length+2<=x or a>=b+2 for x,b in occupied[n])]
            if not choices:raise RuntimeError("route fault placement")
            n,a=choices[int(rng.integers(len(choices)))];add(n,a,a+length,"standalone")
    for n in topo.monitored:
        spans=sorted((x.start,x.stop) for x in result if x.node==n)
        assert all(b<=c for (_,b),(c,_) in zip(spans,spans[1:]))
    return result

class RouteTable:
    def __init__(self,engine,seed):
        self.e=engine;self.seed=seed
        self.nodes=[n for n in engine.topo.monitored if engine.topo.nodes[n].role in ("STP","IGW")]
        self.expected={n:frozenset(range(3)) for n in self.nodes}
        self.installed=self.expected.copy()
        self.attempted=defaultdict(int);self.rejected=defaultdict(int)
        self.total_attempted=0;self.total_rejected=0
    def begin(self,epoch,incidents,faults):
        self.expected={n:frozenset(range(3)) for n in self.nodes}
        # Planned withdrawal is authorized by the desired-state source.
        # It may affect data in the same way as an erroneous omission.
        for x in incidents:
            if x.node in self.expected and x.kind=="maintenance":
                r=np.random.default_rng(np.random.SeedSequence([self.seed,870201,x.id]))
                self.expected[x.node]=frozenset(set(range(3))-{int(r.integers(3))})
        self.installed=self.expected.copy()
        for x in faults:
            if x.kind=="route_fault":
                assert x.node in self.installed
                r=np.random.default_rng(np.random.SeedSequence([self.seed,870202,x.id]))
                zones=r.choice(3,int(x.severity),replace=False)
                self.installed[x.node]=frozenset(self.installed[x.node]-set(map(int,zones)))
        self.attempted.clear();self.rejected.clear()
    def admit(self,node,destination,count):
        if node not in self.installed:return True
        self.attempted[node]+=count;self.total_attempted+=count
        zone=self.e.topo.nodes[destination].zone
        if zone not in self.installed[node]:
            self.rejected[node]+=count;self.total_rejected+=count
            return False
        return True
    def observe(self,node,zones,stats_valid):
        assert node in self.installed and all(z in range(3) for z in zones)
        assert len(set(zones))==len(zones)
        # Compare actual and desired entries only for observed zone groups.
        # No fault schedule or cause label is consulted here.
        mismatch=np.mean([(z in self.installed[node])!=(z in self.expected[node]) for z in zones]) if zones else np.nan
        planned=np.mean([z not in self.expected[node] for z in zones]) if zones else np.nan
        attempted=self.attempted[node]
        return (len(zones)/3.,float(mismatch),float(planned),int(stats_valid),
            float(np.log1p(attempted)) if stats_valid else np.nan,
            self.rejected[node]/attempted if stats_valid and attempted else np.nan)
    def metrics(self):
        return dict(attempted=self.total_attempted,rejected=self.total_rejected,
            monitored_route_nodes=len(self.nodes))
