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

def run(seed,rate,H,reserve,h,m,normal):
    period=h or 30
    net.DT=mon.DT=float(period)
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
    setrate(*alt,reserve)
    start=60+random.Random(seed+99).random()*60
    stop=start+H
    if not normal:
        eng.at(start,setrate,a,b,MAIN)
        eng.at(stop,setrate,a,b,128000)
    # First valid observation is the one received by the decision time.
    switch=None
    streak=0
    def decide(epoch):
        nonlocal switch,streak
        hit=False
        for n in t.ends:
            c=ctrl.fresh.get(n,{})
            lost=sum(v for k,v in c.items() if k[0]=="timeout")
            done=sum(v for k,v in c.items() if k[0]=="complete")
            if lost>=2 and lost>=.05*(lost+done):hit=True
        streak=streak+1 if hit else 0
        if m and switch is None and streak>=m:switch=eng.now+5
    def observe(epoch):
        ctrl.poll(epoch,{n:eng.stats[epoch,n].copy() for n in t.monitored})
        eng.at(eng.now+2,decide,epoch)
    if h:
        for tick in range(h,int(stop+3)+1,h):eng.at(tick,observe,tick//h-1)
    def submit(i,u,v,op):
        eng.audit[i]=Audit(eng)
        eng.transaction(u,v,op,1,choice=int(switch is not None and eng.now>=switch),audit=(i,-1))
    rng=random.Random(seed)
    arrivals=[]
    for i in range(int((stop+3)*rate)):
        ts=(i+rng.random())/rate
        zone=int(rng.random()<.25)
        eng.at(ts,submit,i,rng.choice(groups[zone]),rng.choice(groups[zone+1]),rng.choice(("voice","sms","location")))
        if start<=ts<stop:arrivals.append((i,ts))
    eng.run(stop+40)
    good=[]
    for i,ts in arrivals:
        c=eng.audit[i]
        assert c["completed"]+c["failed"]==1
        good.append(int(c.finish is not None and c.finish-ts<=2))
    load=max((bits/(t.links[edge][0]*(stop+3)) for (edge,kind),bits in eng.bits.items() if kind=='kie'),default=0)
    return start,switch,[ts for i,ts in arrivals],good,load
