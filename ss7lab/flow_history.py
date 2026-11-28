"""Causal fixed-size summaries of observed endpoint-pair distributions.

No subscriber identities, attack metadata, or unobserved event counters.
Only measured and claimed aggregate flows are used by the agent.
"""
from collections import Counter,deque,defaultdict
import numpy as np
from .network import OPS

RECENT=10
REFERENCE=60
MIN_REFERENCE=30
HISTORY_FIELDS=("js","novel_mass","tv","concentration_shift")
MISSING=2**32-1
SCALE=10000

def distribution_shift(current,reference):
    """Jensen-Shannon divergence (bits), novel mass, total variation,
    signed top-pair share change. Inputs contain positive observed counts.
    """
    if sum(current.values())<10 or sum(reference.values())<10:return None
    keys=sorted(set(current)|set(reference))
    p=np.asarray([current.get(k,0) for k in keys],float)
    q=np.asarray([reference.get(k,0) for k in keys],float)
    p/=p.sum();q/=q.sum();m=(p+q)/2
    i=p>0;j=q>0
    js=.5*(np.sum(p[i]*np.log2(p[i]/m[i]))+np.sum(q[j]*np.log2(q[j]/m[j])))
    return (float(np.clip(js,0,1)),float(p[q==0].sum()),float(.5*np.abs(p-q).sum()),float(p.max()-q.max()))

class FlowHistory:
    def __init__(self):
        self.recent=Counter();self.reference=Counter()
        self.rq=deque();self.bq=deque();self.last=None
    def push(self,epoch,flow):
        if self.last is not None and epoch!=self.last+1:
            self.recent.clear();self.reference.clear();self.rq.clear();self.bq.clear()
        self.last=epoch
        flow=Counter({k:int(v) for k,v in flow.items() if v>0})
        self.recent.update(flow);self.rq.append(flow)
        if len(self.rq)>RECENT:
            old=self.rq.popleft();self.recent-=old
            self.reference.update(old);self.bq.append(old)
        if len(self.bq)>REFERENCE:self.reference-=self.bq.popleft()
        a=defaultdict(Counter);b=defaultdict(Counter)
        for (d,op,u,v),n in self.recent.items():a[d,op][u,v]=n
        for (d,op,u,v),n in self.reference.items():b[d,op][u,v]=n
        out=Counter()
        for d in ("in","out"):
            for op in OPS:
                val=distribution_shift(a[d,op],b[d,op]) if len(self.bq)>=MIN_REFERENCE else None
                if val is None:enc=[MISSING]*4
                else:enc=[round(SCALE*v) for v in val[:3]]+[round(SCALE*(val[3]+1.))]
                for f,v in zip(HISTORY_FIELDS,enc):out["history",d,op,f]=int(v)
        return out

def history_features(c):
    out={}
    for d in ("in","out"):
        for op in OPS:
            for f in HISTORY_FIELDS:
                n=c.get(("history",d,op,f),MISSING)
                out["history_"+d+"_"+op+"_"+f]=np.nan if n==MISSING else n/SCALE-(1 if f=="concentration_shift" else 0)
    return out
