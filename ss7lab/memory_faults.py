"""Synthetic finite memory pool with retained allocations and competing benign cache pressure.

Memory quantities are illustrative MiB, not measured SS7 equipment parameters.
The physical mechanism does not expose a fault label to its observer.
"""
from collections import defaultdict
import numpy as np

def extend_memory_schedule(topo,episodes,faults,windows,seed,episode_type):
    rng=np.random.default_rng(np.random.SeedSequence([seed,860001]))
    result=list(faults);occupied=defaultdict(list)
    for x in episodes+list(faults):occupied[x.node].append((x.start,x.stop))
    next_id=max(x.id for x in episodes+list(faults))+1
    def add(n,a,b,mode):
        nonlocal next_id
        result.append(episode_type(next_id,"memory_leak",n,a,b,float(rng.choice([.006,.018,.045])),mode))
        occupied[n].append((a,b));next_id+=1
    for role in ("SP","STP","SCP","IGW"):
        candidates=[x for x in episodes if x.kind=="compromise" and topo.nodes[x.node].role==role
            and not any(x.node==f.node and x.start<f.stop and f.start<x.stop for f in result)]
        if candidates:
            x=candidates[int(rng.integers(len(candidates)))]
            a=x.start;add(x.node,a,min(a+30,x.stop),"overlap")
        else:
            # Retain exact class count without overlapping another technical fault.
            # Use any compatible compromise episode if this role has no free slot.
            candidates=[x for x in episodes if x.kind=="compromise"
                and not any(x.node==f.node and x.start<f.stop and f.start<x.stop for f in result)]
            if not candidates:raise RuntimeError("no compatible memory overlap")
            x=candidates[int(rng.integers(len(candidates)))]
            add(x.node,x.start,min(x.start+30,x.stop),"overlap")
    for role in ("SP","STP","SCP","IGW"):
        for _ in range(2):
            length=int(rng.integers(25,41))
            choices=[(n,a) for n in topo.monitored if topo.nodes[n].role==role
                for a in range(80,windows-length-5)
                if all(a+length+2<=x or a>=b+2 for x,b in occupied[n])]
            if not choices:raise RuntimeError("memory fault placement")
            n,a=choices[int(rng.integers(len(choices)))];add(n,a,a+length,"standalone")
    for n in topo.monitored:
        spans=sorted((x.start,x.stop) for x in result if x.node==n)
        assert all(b<=c for (_,b),(c,_) in zip(spans,spans[1:]))
    return result

class MemoryPool:
    def __init__(self,engine,seed):
        self.e=engine;self.seed=seed
        rng=np.random.default_rng(np.random.SeedSequence([seed,860201]))
        self.capacity={n:float(rng.choice([64.,96.,128.])) for n in engine.topo.monitored}
        self.cache={n:float(rng.uniform(.25,.45))*c for n,c in self.capacity.items()}
        self.retained=defaultdict(float);self.transient=defaultdict(float)
        self.attempted=defaultdict(int);self.rejected=defaultdict(int)
        self.total_attempted=0;self.total_rejected=0
        self.rate={};self.recoveries=0
    def begin(self,epoch,faults):
        rate={x.node:x.severity for x in faults if x.kind=="memory_leak"}
        # Idealized successful cleanup at repair. Transient allocations remain
        # until their actual scheduled release.
        for n in self.rate.keys()-rate.keys():
            self.retained[n]=0.;self.recoveries+=1
        self.rate=rate
        self.attempted.clear();self.rejected.clear()
        for n,c in self.capacity.items():
            r=np.random.default_rng(np.random.SeedSequence([self.seed,860202,epoch,n]))
            # Ordinary cache varies and can cause high memory pressure without a leak.
            x=.86*self.cache[n]+.14*c*float(r.uniform(.25,.50))
            if r.random()<.045:x+=c*float(r.uniform(.12,.55))
            self.cache[n]=float(np.clip(x,.15*c,.99*c))
    def used(self,n):
        return self.cache[n]+self.retained[n]+self.transient[n]
    def admit(self,n,count):
        if n not in self.capacity:return True
        self.attempted[n]+=count;self.total_attempted+=count
        buffer=.12*count
        retained=self.rate.get(n,0.)*count
        if self.used(n)+buffer+retained>self.capacity[n]:
            self.rejected[n]+=count;self.total_rejected+=count
            return False
        self.transient[n]+=buffer;self.retained[n]+=retained
        self.e.at(self.e.now+.25,self.release,n,buffer)
        return True
    def release(self,n,buffer):
        self.transient[n]=max(0.,self.transient[n]-buffer)
    def observe(self,n):
        return self.used(n)/self.capacity[n],int(self.attempted[n]),int(self.rejected[n])
    def metrics(self):
        return dict(attempted=self.total_attempted,rejected=self.total_rejected,
            idealized_cleanups=self.recoveries,capacity_mib=self.capacity)
