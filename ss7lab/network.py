"""Independent, offline discrete-event transport. No sockets or real addressing."""
from dataclasses import dataclass
from collections import defaultdict, Counter, deque
import heapq, itertools, math
import numpy as np

OPS=("voice","intl_voice","sms","mobility","location","other")
DT=30.
# Symbolic stage codes already used by the abstract transaction engine.
# They are not actual ISUP/MAP message decoders.
def stage_count(op):return 5 if op in ("voice","intl_voice") else 2
@dataclass(frozen=True)
class Node:
    id:int
    role:str
    zone:int

class Topology:
    def __init__(self,seed):
        rng=np.random.default_rng(seed)
        self.nodes={};self.links={};self.adj=defaultdict(set)
        self.masters=[];self.ends=[];self.external=[];self.cache={}
        def add(role,z):
            i=len(self.nodes);self.nodes[i]=Node(i,role,z);return i
        def link(a,b,cap):
            for u,v in ((a,b),(b,a)):
                self.links[u,v]=(cap,float(rng.uniform(.002,.005)))
                self.adj[u].add(v)
        core=[]
        for z in range(3):
            a=add("STP",z);b=add("STP",z);core.extend((a,b));self.masters.append(a)
            link(a,b,128000)
            for role in ["SP"]*int(rng.integers(2,5))+["SCP"]:
                n=add(role,z);self.ends.append(n);link(n,a,64000);link(n,b,64000)
        for a,b in itertools.combinations(core,2):
            if (a,b) not in self.links:link(a,b,128000)
        for z in range(2):
            n=add("IGW",z);e=add("EXT",z);self.external.append(e)
            for a in core[2*z:2*z+2]:link(n,a,64000)
            link(n,e,64000)
        self.monitored=[n for n in self.nodes if self.nodes[n].role!="EXT"]
        self.owner={n:self.masters[self.nodes[n].zone] for n in self.monitored}
        # A master is observed by a different master; no self polling.
        for i,n in enumerate(self.masters):self.owner[n]=self.masters[(i+1)%3]
    def path(self,a,b,failed=frozenset(),choice=0):
        if a==b:return (a,)
        key=(a,b,failed,choice%2)
        if key in self.cache:return self.cache[key]
        q=deque([(a,)]);seen={a};result=()
        while q:
            p=q.popleft()
            if p[-1]==b:result=p;break
            # Only STP and IGW may forward transit traffic.
            if len(p)>1 and self.nodes[p[-1]].role not in ("STP","IGW"):continue
            for n in sorted(self.adj[p[-1]],reverse=bool(choice%2)):
                if n not in seen and (p[-1],n) not in failed:
                    seen.add(n);q.append(p+(n,))
        self.cache[key]=result
        return result

class Engine:
    def __init__(self,topo,seed):
        self.topo=topo;self.rng=np.random.default_rng(seed)
        self.now=0.;self.events=[];self.serial=itertools.count()
        self.free=defaultdict(float);self.failed=frozenset()
        self.stats=defaultdict(Counter);self.tap=defaultdict(Counter)
        self.bits=Counter();self.drops=Counter();self.sent=Counter()
        self.flow_observation=False;self.flow=defaultdict(Counter)
        self.holding_rng=None
        self.stage_observation=False;self.stage_stats=defaultdict(Counter)
        # Optional defensive surrogate for node-local processing degradation.
        # Disabled by default so historical experiments remain reproducible.
        self.processor_stress={};self.processor_free=defaultdict(float)
        self.worker_blocked={}
        self.memory_pool=None
        self.route_table=None
        self.service_policy=None
        # Audit only: never included in the observed KIE or model inputs.
        self.audit=defaultdict(Counter)
        self.exposure_enabled=False;self.exposure=Counter()
        self.episode_exposure_enabled=False;self.episode_exposure=defaultdict(Counter)
    def at(self,t,fn,*args):
        assert t>=self.now-1e-8
        heapq.heappush(self.events,(t,next(self.serial),fn,args))
    def run(self,until):
        while self.events and self.events[0][0]<until:
            self.now,_,fn,args=heapq.heappop(self.events);fn(*args)
        self.now=until
    def count(self,n,key,v):
        self.stats[int(self.now//DT),n][key]+=v
    def worker_available(self,node):
        span=self.worker_blocked.get(node)
        return span is None or not (span[0]<=self.now<span[1])
    def send(self,a,b,op,count,size,done,kind="data",choice=0,audit=None,stage=None):
        path=self.topo.path(a,b,self.failed,choice)
        if not path:
            self.drops[kind]+=count;done(False);return
        self._hop(path,0,op,count,size,done,kind,audit,stage)
    def _hop(self,path,i,op,count,size,done,kind,audit=None,stage=None):
        if i==len(path)-1:done(True);return
        u,v=path[i:i+2];k=(u,v);cap,prop=self.topo.links[k]
        if kind=="data" and not self.worker_available(u):
            self.drops[kind]+=count;self.count(u,("drop",),count)
            done(False);return
        if kind=="data" and self.route_table is not None and not self.route_table.admit(u,path[-1],count):
            self.drops[kind]+=count;self.count(u,("drop",),count)
            done(False);return
        if kind=="data" and self.service_policy is not None and not self.service_policy.admit(u,op,count):
            self.drops[kind]+=count;self.count(u,("drop",),count)
            done(False);return
        if kind=="data" and self.memory_pool is not None and not self.memory_pool.admit(u,count):
            self.drops[kind]+=count;self.count(u,("drop",),count)
            done(False);return
        # Batch serialization; one outcome per batch, explicitly an approximation.
        service=size*count*8/cap
        # A compromised node may consume additional local processing time before
        # forwarding data. This is a generic capacity-derating surrogate, not an
        # implementation of any exploit or protocol manipulation. The backlog is
        # node-local and affects ordinary data sharing that processor; KIE stays
        # on its separately provisioned management path.
        ready=max(self.now,self.processor_free[u]) if kind=="data" else self.now
        stress=float(self.processor_stress.get(u,0.)) if kind=="data" else 0.
        if kind=="data":
            wait=max(ready-self.now,0.)
            extra=count*(.0007+.0035*min(stress,1.5))*getattr(self,"processor_extra_scale",1.) if stress>0 else 0.
            extra+=count*getattr(self,"processor_background",{}).get(u,0.)
            if getattr(self.topo,"processing_telemetry_enabled",False):
                # Ordinary node-health telemetry. A small baseline busy time is
                # present for all forwarded traffic; compromise adds processing
                # work and any carried backlog becomes observable.
                base=count*.00012
                self.count(u,("proc","messages"),count)
                self.count(u,("proc","busy_us"),int(round((base+extra)*1e6)))
                self.count(u,("proc","queue_us"),int(round(wait*1e6)))
            if extra>0:
                ready += extra
                self.processor_free[u]=ready
        start=max(ready,self.free[k])
        if k in self.failed or start-self.now+service>1.5:
            self.drops[kind]+=count
            if kind=="data":self.count(u,("drop",),count)
            done(False);return
        self.free[k]=start+service
        self.bits[k,kind]+=size*count*8
        self.sent[kind]+=count
        # Simplified link error + bounded retry using same FIFO capacity.
        self.at(start+service+prop,self._arrival,path,i,op,count,size,done,kind,0,audit,stage)
    def _arrival(self,path,i,op,count,size,done,kind,retry,audit=None,stage=None):
        u,v=path[i:i+2];k=(u,v);cap,prop=self.topo.links[k]
        if kind=="data" and not self.worker_available(v):
            self.drops[kind]+=count;self.count(v,("drop",),count)
            done(False);return
        if k in self.failed or self.rng.random()<.001:
            if retry==0 and k not in self.failed:
                start=max(self.now,self.free[k]);dur=size*count*8/cap
                if start-self.now+dur<=1.5:
                    self.free[k]=start+dur;self.bits[k,kind]+=size*count*8
                    self.sent[kind]+=count
                    self.at(start+dur+prop,self._arrival,path,i,op,count,size,done,kind,1,audit,stage);return
            self.drops[kind]+=count
            if kind=="data":self.count(u,("drop",),count)
            done(False);return
        if kind=="data":
            epoch=int(self.now//DT)
            if audit is not None:
                eid,target=audit
                if self.episode_exposure_enabled:
                    self.episode_exposure[epoch][eid,u]+=count
                    self.episode_exposure[epoch][eid,v]+=count
                if self.exposure_enabled:
                    self.exposure[epoch,u]+=count
                    self.exposure[epoch,v]+=count
                if u==target or v==target:
                    self.audit[eid]["target_hop_messages"]+=count
                    self.audit[eid]["epoch:"+str(epoch)]+=count
            # Acknowledged transfer accounting: both ends count same successful hop.
            self.count(u,("out",v,op),count);self.count(v,("in",u,op),count)
            self.tap[epoch,u][("out",v,op)]+=count
            self.tap[epoch,v][("in",u,op)]+=count
            if self.stage_observation and stage is not None:
                assert 0<=stage<stage_count(op)
                self.stage_stats[epoch,u]["stage","out",op,stage]+=count
                self.stage_stats[epoch,v]["stage","in",op,stage]+=count
            if self.flow_observation:
                # Endpoint identities available in the abstract signaling envelope.
                # Only successful observed hops; no scenario or ground-truth fields.
                for n,d in ((u,"out"),(v,"in")):
                    self.flow[epoch,n][d,op,path[0],path[-1]]+=count
            if i==0:self.count(u,("origin",op),count)
            if i==len(path)-2:self.count(v,("term",op),count)
            if i>0:self.count(u,("relay",op),count)
        self._hop(path,i+1,op,count,size,done,kind,audit,stage)
    def transaction(self,a,b,op,n,choice=0,audit=None):
        if audit is not None:self.audit[audit[0]]["started"]+=n
        # International class follows endpoint domain, not scenario labels.
        if op in ("voice","intl_voice") and (a in self.topo.external or b in self.topo.external):op="intl_voice"
        # Symbolic ISUP setup/answer/release or TCAP request/result.
        # Subsequent stages exist only after preceding delivery, not as independent Poisson messages.
        stages=[(a,b,90),(b,a,60),(b,a,55),(a,b,60),(b,a,45)] if op in ("voice","intl_voice") else [(a,b,105),(b,a,120)]
        def step(i):
            if i==len(stages):
                self.count(a,("complete",op),n)
                if audit is not None:self.audit[audit[0]]["completed"]+=n
                return
            u,v,size=stages[i]
            def next_stage(ok):
                if ok:
                    lag=0.15 if op in ("voice","intl_voice") and i==2 else .01
                    if self.holding_rng is not None and op in ("voice","intl_voice") and i==2:
                        sampler=getattr(self,"holding_sampler",None)
                        lag=float(sampler(self.holding_rng) if sampler is not None else np.clip(self.holding_rng.lognormal(np.log(70.),.8),5.,600.))
                        if hasattr(self,"holding_draws"):self.holding_draws.append((lag,n))
                    self.at(self.now+lag,step,i+1)
                else:
                    self.count(a,("timeout",op),n)
                    if audit is not None:self.audit[audit[0]]["failed"]+=n
            self.send(u,v,op,n,size,next_stage,choice=choice,audit=audit,stage=i)
        self.count(a,("begin",op),n);step(0)
