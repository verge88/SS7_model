"""Sampled allocation/free bookkeeping with delayed legitimate frees.
Tracks anonymous allocation tokens, never episode labels or leak-rate fields.
Illustrative simulation, not OS allocator instrumentation.
"""
from collections import defaultdict
import numpy as np

class AllocationLedger:
    def __init__(self,seed,capacity,sample=.10):
        self.capacity=capacity;self.sample=float(sample)
        assert 0<self.sample<=1
        self.rng=np.random.default_rng(np.random.SeedSequence([seed,900201]))
        self.live=defaultdict(dict);self.next_token=0
        self.alloc_events=0;self.sampled_events=0;self.free_events=0
        self.sampled_bytes=0.;self.released_bytes=0.
    def allocate(self,n,now,amount):
        assert amount>0
        self.alloc_events+=1
        if self.rng.random()>=self.sample:return None
        token=self.next_token;self.next_token+=1
        self.live[n][token]=(float(now),float(amount))
        self.sampled_events+=1;self.sampled_bytes+=amount
        return token
    def free(self,n,token,amount):
        if token is None:return
        started,live=self.live[n][token]
        assert amount>=0 and amount<=live+1e-8
        self.free_events+=1;self.released_bytes+=min(amount,live)
        remaining=live-amount
        if remaining<=1e-8:del self.live[n][token]
        else:self.live[n][token]=(started,remaining)
    def observe(self,n,now):
        # Causal snapshot of only sampled live allocations. Ordinary long-lived
        # buffers can be overdue; neither age nor amount proves a leak.
        records=list(self.live[n].values())
        total=sum(v for _,v in records)
        old60=sum(v for t,v in records if now-t>=60.)
        old120=sum(v for t,v in records if now-t>=120.)
        c=self.capacity[n]
        return (total/c,old60/c,old120/c,float(np.log1p(len(records))))
    def metrics(self):
        live=sum(v for q in self.live.values() for _,v in q.values())
        assert np.isclose(self.sampled_bytes-self.released_bytes,live,atol=1e-4)
        return dict(sample_fraction=self.sample,allocation_events=self.alloc_events,
            sampled_allocations=self.sampled_events,sampled_free_events=self.free_events,
            sampled_allocated_mib=self.sampled_bytes,sampled_released_mib=self.released_bytes,
            sampled_live_mib=live)
