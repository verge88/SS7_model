"""Synthetic external observer. Features derive only from observed outcomes.
The independent management plane and access to process counters are assumptions,
not a hardware attestation or implemented operator protocol.
"""
from collections import defaultdict,Counter
import numpy as np
from .network import DT
from .monitor import measured

class HealthObserver:
    def __init__(self,engine,seed,worker_watchdog=False):
        self.e=engine;self.seed=seed
        self.links=sorted(engine.topo.links)
        self.records=defaultdict(list)
        self.edge_rows=[];self.current={}
        self.worker_watchdog=worker_watchdog;self.worker_records=defaultdict(list)
        self.memory_records={}
        self.route_records={}
        self.lifecycle_records={}
    def schedule(self,epoch):
        # Independent missing-observation stream, not tied to incident labels.
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,820101,epoch]))
        for u,v in self.links:
            if rng.random()<.02:continue
            for offset in (2.,12.,22.):
                self.e.at(epoch*DT+offset,self.send,epoch,u,v)
        if self.worker_watchdog:
            for n in self.e.topo.monitored:
                r=np.random.default_rng(np.random.SeedSequence([self.seed,850102,epoch,n]))
                for offset in (3.,13.,23.):
                    if r.random()>=.05:self.e.at(epoch*DT+offset,self.worker_probe,epoch,n)
        if self.e.memory_pool is not None:
            for n in self.e.topo.monitored:
                r=np.random.default_rng(np.random.SeedSequence([self.seed,860103,epoch,n]))
                if r.random()>=.05:self.e.at(epoch*DT+27.,self.memory_probe,epoch,n)
        if self.e.route_table is not None:
            for n in self.e.route_table.nodes:
                self.e.at(epoch*DT+27.5,self.route_probe,epoch,n)
    def route_probe(self,epoch,node):
        r=np.random.default_rng(np.random.SeedSequence([self.seed,870103,epoch,node]))
        zones=[int(z) for z in r.choice(3,2,replace=False) if r.random()>=.05]
        stats_valid=r.random()>=.05
        self.route_records[epoch,node]=self.e.route_table.observe(node,zones,stats_valid)
    def memory_probe(self,epoch,node):
        # Snapshot before the next workload epoch; no schedule or incident label.
        pressure,attempted,rejected=self.e.memory_pool.observe(node)
        r=np.random.default_rng(np.random.SeedSequence([self.seed,860104,epoch,node]))
        self.memory_records[epoch,node]=(float(np.clip(pressure+r.normal(0,.012),0.,1.5)),
            rejected/max(attempted,1),float(attempted>0))
        if self.e.memory_pool.ledger is not None:
            # Separate 10% missing rate and noisy quantized sampled amounts.
            r=np.random.default_rng(np.random.SeedSequence([self.seed,900203,epoch,node]))
            if r.random()>=.10:
                z=self.e.memory_pool.ledger.observe(node,self.e.now)
                self.lifecycle_records[epoch,node]=tuple(
                    float(max(0.,round(v+r.normal(0,.002),4))) for v in z)
    def worker_probe(self,epoch,node):
        # Local watchdog transaction through the very same availability gate
        # used by data forwarding. Management agent remains separate.
        self.worker_records[epoch,node].append(int(self.e.worker_available(node)))
    def send(self,epoch,u,v):
        start=self.e.now
        rec=[0,np.nan]
        self.records[epoch,u,v].append(rec)
        def done(ok):
            if ok and self.e.now<(epoch+1)*DT:
                rec[:]=[1,(self.e.now-start)*1000]
        # Direct one-hop reachability, not an end-to-end reroutable KIE.
        # Uses actual simulated FIFO transport, link losses and bounded retry.
        self.e._hop((u,v),0,"probe",1,64,done,"probe")
    def close(self,epoch,faults):
        e=self.e
        # Evaluation-only edge labels; never used in feature construction.
        failed=set()
        for x in faults:
            if x.kind=="link_failure":
                p=min(e.topo.adj[x.node]);failed.add(tuple(sorted((x.node,p))))
        outcomes={}
        for u,v in self.links:
            r=self.records.pop((epoch,u,v),[])
            outcomes[u,v]=(len(r),sum(x[0] for x in r),
                max((x[1] for x in r if x[0]),default=np.nan))
        for u,v in self.links:
            if u>=v:continue
            a,b=outcomes[u,v],outcomes[v,u]
            available=a[0]>=2 and b[0]>=2
            alarm=available and a[1]==0 and b[1]==0
            self.edge_rows.append(dict(t=epoch,u=u,v=v,sent_uv=a[0],ok_uv=a[1],
                sent_vu=b[0],ok_vu=b[1],available=int(available),alarm=int(alarm),
                failed=int((u,v) in failed)))
        self.current={}
        for n in e.topo.monitored:
            rr=[outcomes[k] for k in self.links if n in k]
            avail=[r for r in rr if r[0]]
            rtt=[r[2] for r in avail if r[1]]
            d=dict(health_probe_coverage=len(avail)/max(len(rr),1),
                health_probe_min_success=min((r[1]/r[0] for r in avail),default=np.nan),
                health_probe_failed_fraction=(sum(r[1]==0 for r in avail)/len(avail) if avail else np.nan),
                health_probe_max_rtt=max(rtt,default=np.nan))
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,820102,epoch,n]))
            valid=rng.random()>=.05
            d["health_proc_valid"]=int(valid)
            # External agent sees noisy generic busy/message/queue counters,
            # before report masking; never reads processor_stress or fault type.
            c=measured(Counter({k:v for k,v in e.stats[epoch,n].items()
                                if k[0]=="proc"}),rng,miss=.015,extra=.007) if valid else Counter()
            messages=c["proc","messages"]
            d["health_proc_messages"]=np.log1p(messages) if valid else np.nan
            d["health_proc_busy_per_message"]=c["proc","busy_us"]/messages if valid and messages else np.nan
            d["health_proc_queue_per_message"]=c["proc","queue_us"]/messages if valid and messages else np.nan
            if self.worker_watchdog:
                samples=self.worker_records.pop((epoch,n),[])
                d["health_worker_coverage"]=len(samples)/3.
                d["health_worker_success"]=float(np.mean(samples)) if samples else np.nan
            if e.memory_pool is not None:
                z=self.memory_records.pop((epoch,n),None)
                d["health_mem_valid"]=int(z is not None)
                d["health_mem_pressure"]=z[0] if z is not None else np.nan
                d["health_mem_reject_ratio"]=z[1] if z is not None and z[2] else np.nan
            if e.route_table is not None:
                z=self.route_records.pop((epoch,n),None)
                if z is None:z=(0.,np.nan,np.nan,0.,np.nan,np.nan)
                for k,v in zip(("audit_coverage","mismatch","authorized_withdrawal","stats_valid","lookup_log","reject_ratio"),z):
                    d["health_route_"+k]=v
            if e.memory_pool is not None and e.memory_pool.ledger is not None:
                z=self.lifecycle_records.pop((epoch,n),None)
                d["life_valid"]=int(z is not None)
                for i,k in enumerate(("live","overdue60","overdue120","count_log")):
                    d["life_"+k]=z[i] if z is not None else np.nan
            self.current[n]=d
    def features(self,node):
        return self.current[node].copy()
