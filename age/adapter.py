"""SS7 adapter. Isolated process, one history per run, same offered trace."""
import random
from collections import Counter
import ss7lab.network as net
import ss7lab.monitor as mon

LOAD = [12,16]
RESERVE = [6000,128000]
MAIN = 11000
class Audit(Counter):
    finish = None
    def __init__(self, engine):
        super().__init__()
        self.engine = engine
    def __setitem__(self,k,v):
        if k=="completed": self.finish=self.engine.now
        super().__setitem__(k,v)

from controller import Control,STEP
def run(seed,rate,H,reserve,other,mode,normal,charge,kind):
    mode=(*mode,charge)
    thinning=random.Random(177235+seed)
    assert 0<=charge<min(reserve,other)
    net.DT=mon.DT=5.
    # Busier direction: return legs (160,120,120 B) for affected pairs.

    t=net.Topology(seed)
    eng=net.Engine(t,seed+100000)
    ctrl=mon.Hierarchy(eng,seed)
    a,b=t.masters[:2]
    alt=[next(n for n in t.adj[x] if t.nodes[n].role=="STP" and t.nodes[n].zone==t.nodes[x].zone) for x in (a,b)]
    groups=[[n for n in t.ends if t.nodes[n].zone==j] for j in range(3)]
    p=groups[0][0];q=groups[1][0]
    assert t.path(p,q)[1:3]==(a,b) and t.path(p,q,choice=1)[1:3]==tuple(alt)
    def setrate(x,y,v):
        for k in ((x,y),(y,x)):t.links[k]=(v,t.links[k][1])
    allocation=[reserve]
    def assign(v):
        allocation[0]=v
        setrate(*alt,v)
        k=tuple(reversed(alt))
        t.links[k]=(v-policy.charge,t.links[k][1])
    policy=Control(mode,8*400/3,seed,8*760/3,(t.links[(a,b)][0],reserve))
    assign(reserve)
    start=60+random.Random(seed+99).random()*60
    stop=start+H
    change=start+H*random.Random(seed+17665).uniform(.25,.75)
    if kind=="cycle":
        eng.at(start+40,assign,other)
        eng.at(start+80,assign,reserve)
    elif reserve!=other:eng.at(change,assign,other)
    if not normal:
        eng.at(start,setrate,a,b,MAIN)
        eng.at(stop,setrate,a,b,128000)
    # First valid observation is the one received by the decision time.
    def decide(tick,estimate):
        hit=False
        for n in t.ends:
            c=ctrl.fresh.get(n,{})
            lost=sum(v for k,v in c.items() if k[0]=="timeout")
            done=sum(v for k,v in c.items() if k[0]=="complete")
            if lost>=2 and lost>=.05*(lost+done):hit=True
        policy.decide(tick,hit,estimate)
    snapshots={0:t.links[tuple(reversed(alt))][0]}
    def observe(tick):
        policy.review(tick,max(0.,max(eng.free[(a,b)],eng.free[(b,a)])-tick),
                      max(0.,max(eng.free[tuple(alt)],eng.free[tuple(reversed(alt))])-tick),allocation[0])
        assign(allocation[0])
        snapshots[tick]=t.links[tuple(reversed(alt))][0]
        policy.sample(t.links[(a,b)][0],snapshots[tick])
        wait=max(eng.free[(a,b)],eng.free[(b,a)])-tick
        if not policy.due(tick,wait,max(eng.free[tuple(alt)],eng.free[tuple(reversed(alt))])-tick):return
        epoch=tick//5-1
        ctrl.poll(epoch,{n:eng.stats[epoch,n]+eng.stats[epoch-1,n] for n in t.monitored})
        # Delayed report of allocated spare service, NOT the fault state.
        eng.at(tick+2,decide,tick,snapshots[tick-5])
    def submit(i,u,v,op):
        eng.audit[i]=Audit(eng)
        relevant=t.nodes[u].zone==0
        choice=policy.dispatch(eng.now,(eng.free[a,b],eng.free[b,a],eng.free[tuple(alt)],eng.free[tuple(reversed(alt))]),relevant)
        eng.transaction(u,v,op,1,choice=choice,audit=(i,-1))
    for tick in range(5,int(stop+3)+1,5):eng.at(tick,observe,tick)
    def measure(tick):
        policy.measure(tick,(eng.free[a,b],eng.free[b,a],eng.free[tuple(alt)],eng.free[tuple(reversed(alt))]))
    for k in range(1,int((stop+3)/STEP)+1):eng.at(k*STEP,measure,k*STEP)
    rng=random.Random(seed)
    arrivals=[]
    for i in range(int((stop+3)*rate)):
        ts=(i+rng.random())/rate
        if kind=="burst" and not start+40<=ts<start+80 and thinning.random()<.25:continue
        zone=int(rng.random()<.25)
        eng.at(ts,submit,i,rng.choice(groups[zone]),rng.choice(groups[zone+1]),rng.choice(("voice","sms","location")))
        if start<=ts<stop:arrivals.append((i,ts))
    eng.run(stop+40)
    good=[]
    for i,ts in arrivals:
        c=eng.audit[i]
        assert c["completed"]+c["failed"]==1
        good.append(int(c.finish is not None and c.finish-ts<=2))
    bits=sum(v for (edge,kind),v in eng.bits.items() if kind=="kie")
    return start,[ts for i,ts in arrivals],good,policy.summary(bits),change
