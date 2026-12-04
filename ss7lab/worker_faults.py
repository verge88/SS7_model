"""Opt-in simulated process unavailability, independent of KIE delivery.
No real protocol messages. Labels are for evaluation, not observations.
"""
import numpy as np
from collections import defaultdict
from .network import DT

def extend_schedule(topo,episodes,faults,windows,seed,episode_type):
    rng=np.random.default_rng(np.random.SeedSequence([seed,850001]))
    result=list(faults);occupied=defaultdict(list)
    for x in episodes+list(faults):occupied[x.node].append((x.start,x.stop))
    next_id=max(x.id for x in episodes+list(faults))+1
    def add(n,a,b,mode):
        nonlocal next_id
        result.append(episode_type(next_id,"worker_outage",n,a,b,float(rng.choice([.35,.65,1.])),mode))
        occupied[n].append((a,b));next_id+=1
    # Four overlap cases, distributed across the non-compromise attack classes.
    for kind in ("sms_interception","location_tracking","signalling_dos","irsf"):
        candidates=[x for x in episodes if x.kind==kind and not any(
            x.node==f.node and x.start<f.stop and f.start<x.stop for f in result)]
        assert candidates
        x=candidates[int(rng.integers(len(candidates)))]
        a=x.start+int(rng.integers(0,5));add(x.node,a,min(a+20,x.stop),"overlap")
    for role in ("SP","STP","SCP","IGW"):
        for _ in range(2):
            length=int(rng.integers(20,36))
            choices=[(n,a) for n in topo.monitored if topo.nodes[n].role==role
                for a in range(80,windows-length-5)
                if all(a+length+2<=x or a>=b+2 for x,b in occupied[n])]
            if not choices:raise RuntimeError("worker outage placement")
            n,a=choices[int(rng.integers(len(choices)))];add(n,a,a+length,"standalone")
    for n in topo.monitored:
        spans=sorted((x.start,x.stop) for x in result if x.node==n)
        assert all(b<=c for (_,b),(c,_) in zip(spans,spans[1:]))
    return result

def blocked_windows(epoch,incidents,faults,seed):
    """Recurring unavailability per fault epoch, benign short maintenance
    interruptions as competing negatives. No direct label in watchdog data.
    """
    out={}
    for x in incidents:
        if x.kind=="maintenance":
            rng=np.random.default_rng(np.random.SeedSequence([seed,850201,epoch,x.node]))
            length=float(rng.uniform(1.,5.));start=float(rng.uniform(0.,DT-length))
            out[x.node]=(epoch*DT+start,epoch*DT+start+length)
    for x in faults:
        if x.kind!="worker_outage":continue
        rng=np.random.default_rng(np.random.SeedSequence([seed,850202,epoch,x.node]))
        length=DT*x.severity;start=float(rng.uniform(0.,DT-length))
        out[x.node]=(epoch*DT+start,epoch*DT+start+length)
    return out
