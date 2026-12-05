"""Abstract local service-admission configuration in offline SS7 simulator.

No protocol addresses, operational configuration or attack payloads.
A wrong local service enable/disable entry causes real simulated hop
rejection. Authorized maintenance updates desired and installed policy.
Independent desired-policy trust and audit access are assumptions.
"""
from collections import defaultdict
import numpy as np
from .network import OPS

def extend_policy_schedule(topo,episodes,faults,windows,seed,episode_type):
    rng=np.random.default_rng(np.random.SeedSequence([seed,980001]))
    result=list(faults);occupied=defaultdict(list)
    for x in episodes+list(faults):occupied[x.node].append((x.start,x.stop))
    next_id=max(x.id for x in episodes+list(faults))+1
    for role in ("SP","STP","SCP","IGW"):
        for _ in range(2):
            length=int(rng.integers(20,36))
            choices=[(n,a) for n in topo.monitored if topo.nodes[n].role==role
                for a in range(80,windows-length-5)
                if all(a+length+2<=x or a>=b+2 for x,b in occupied[n])]
            if not choices:raise RuntimeError("service policy placement")
            n,a=choices[int(rng.integers(len(choices)))]
            result.append(episode_type(next_id,"service_config_fault",n,a,a+length,
                float(rng.choice([1.,2.])),"standalone"))
            next_id+=1;occupied[n].append((a,a+length))
    return result

class ServicePolicy:
    def __init__(self,engine,seed):
        self.e=engine;self.seed=seed;self.nodes=list(engine.topo.monitored)
        self.expected={n:frozenset(OPS) for n in self.nodes}
        self.installed=self.expected.copy()
        self.rows=[];self.attempted=0;self.rejected=0
        self.authorized_rejected=0;self.unexpected_rejected=0
    def choose(self,tag,eid,count):
        r=np.random.default_rng(np.random.SeedSequence([self.seed,tag,eid]))
        return frozenset(str(x) for x in r.choice(OPS,count,replace=False))
    def begin(self,epoch,incidents,faults):
        self.expected={n:frozenset(OPS) for n in self.nodes}
        for x in incidents:
            if x.node in self.expected and x.kind=="maintenance":
                self.expected[x.node]-=self.choose(980101,x.id,1)
        self.installed=self.expected.copy()
        for x in faults:
            if x.kind=="service_config_fault":
                assert x.node in self.installed
                self.installed[x.node]-=self.choose(980102,x.id,int(x.severity))
    def admit(self,node,op,count):
        if node not in self.installed:return True
        self.attempted+=count
        if op in self.installed[node]:return True
        self.rejected+=count
        if op in self.expected[node]:self.unexpected_rejected+=count
        else:self.authorized_rejected+=count
        return False
    def observe(self,node,services):
        assert len(set(services))==len(services) and set(services)<=set(OPS)
        # Compare actual vs desired entries only where observed. No episode
        # labels, truth of the whole configuration or rejection counters.
        return dict(observed=len(services),
            mismatch=sum((s in self.expected[node])!=(s in self.installed[node]) for s in services),
            authorized_disabled=sum(s not in self.expected[node] for s in services))
    def snapshot(self,epoch):
        for n in self.nodes:
            r=np.random.default_rng(np.random.SeedSequence([self.seed,980103,epoch,n]))
            services=[] if r.random()<.05 else [str(s) for s in r.choice(OPS,3,replace=False) if r.random()>=.05]
            self.rows.append(dict(t=epoch,nid=n,**self.observe(n,services)))
    def metrics(self):
        assert self.rejected==self.authorized_rejected+self.unexpected_rejected
        return dict(attempted=self.attempted,rejected=self.rejected,
            authorized_rejected=self.authorized_rejected,unexpected_rejected=self.unexpected_rejected,
            audit_rows=len(self.rows))
