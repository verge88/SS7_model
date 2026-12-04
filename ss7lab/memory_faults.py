"""V6 opt-in resource-retention surrogate, not a real OS memory allocator.

State is normalized to node capacity. Workload-dependent resident memory and
ordinary persistent cache growth occur in every class. A memory retention
fault accumulates unreleased allocations on data processing; saturation adds
processing time. An independent noisy resource observer reads resident usage,
not the retention rate, fault schedule or hidden ground truth.
"""
from collections import defaultdict
import numpy as np

def extend_schedule(topo,episodes,faults,windows,seed,episode_type):
    rng=np.random.default_rng(np.random.SeedSequence([seed,860001]))
    result=list(faults);occupied=defaultdict(list)
    for x in episodes+list(faults):occupied[x.node].append((x.start,x.stop))
    next_id=max(x.id for x in episodes+list(faults))+1
    def add(n,a,b,mode):
        nonlocal next_id
        result.append(episode_type(next_id,"memory_retention",n,a,b,float(rng.choice([.025,.045,.075])),mode))
        occupied[n].append((a,b));next_id+=1
    for kind in ("sms_interception","location_tracking","signalling_dos","irsf"):
        candidates=[x for x in episodes if x.kind==kind and not any(
            x.node==f.node and x.start<f.stop and f.start<x.stop for f in result)]
        assert candidates
        x=candidates[int(rng.integers(len(candidates)))]
        a=x.start+int(rng.integers(0,5));add(x.node,a,min(a+20,x.stop),"overlap")
    for role in ("SP","STP","SCP","IGW"):
        for _ in range(2):
            length=int(rng.integers(22,37))
            choices=[(n,a) for n in topo.monitored if topo.nodes[n].role==role
                for a in range(80,windows-length-5)
                if all(a+length+2<=x or a>=b+2 for x,b in occupied[n])]
            if not choices:raise RuntimeError("memory retention placement")
            n,a=choices[int(rng.integers(len(choices)))];add(n,a,a+length,"standalone")
    for n in topo.monitored:
        spans=sorted((x.start,x.stop) for x in result if x.node==n)
        assert all(b<=c for (_,b),(c,_) in zip(spans,spans[1:]))
    return result

class MemoryPlant:
    def __init__(self,topo,seed):
        self.nodes=tuple(topo.monitored);self.seed=seed
        # Nominal workload scale by role, not the episode or observed label.
        self.ref={n:{"SP":120.,"STP":350.,"SCP":160.,"IGW":120.}[topo.nodes[n].role] for n in self.nodes}
        self.cache={n:.10 for n in self.nodes}
        self.base={n:.22 for n in self.nodes}
        self.retained={n:0. for n in self.nodes}
        self.rate={};self.work=defaultdict(int);self.samples={}
    def fraction(self,n):
        return min(1.,self.base[n]+self.cache[n]+self.retained[n])
    def begin(self,epoch,faults):
        self.rate={x.node:x.severity for x in faults if x.kind=="memory_retention"}
        for n in self.nodes:
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,860101,epoch,n]))
            load=min(self.work[n]/self.ref[n],1.5)
            self.base[n]=.18+.16*load
            # Ordinary cached objects and benign long-lived pressure bursts.
            jump=float(rng.uniform(.04,.18)) if rng.random()<.025 else 0.
            self.cache[n]=float(np.clip(.96*self.cache[n]+.004+rng.normal(0,.018)+jump,.02,.48))
            # Model repair/reclamation after injection ceases, not instant normality.
            if n not in self.rate:self.retained[n]*=.70
        self.work=defaultdict(int)
    def service(self,n,count):
        if n not in self.ref:return 0.
        self.work[n]+=count
        # Charge a retained fraction per processed unit; no label is emitted.
        self.retained[n]=min(.85,self.retained[n]+self.rate.get(n,0.)*count/self.ref[n])
        pressure=max(0.,(self.fraction(n)-.65)/.35)
        return count*.008*pressure**2
    def close(self,epoch):
        for n in self.nodes:
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,860102,epoch,n]))
            valid=rng.random()>=.05
            v=float(np.clip(self.fraction(n)+rng.normal(0,.025),0.,1.)) if valid else np.nan
            self.samples[epoch,n]={"health_memory_valid":int(valid),"health_memory_fraction":v}
    def observe(self,epoch,n):
        # Consume immutable end-of-window observation; never read current state.
        return self.samples.pop((epoch,n))
