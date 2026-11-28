"""Read existing authenticated KIE link counters, never simulator truth."""
import numpy as np
from .network import OPS

def link_snapshot(topo,fresh,links):
    """Directed link/service counts, average independently received ends.
    Both ends required for internal links. Boundary links have one monitored
    end; no inference of unavailable counters or extra payload."""
    x=np.full((len(links),len(OPS)),np.nan,np.float32)
    monitored=set(topo.monitored)
    for k,(u,v) in enumerate(links):
        need=[n for n in (u,v) if n in monitored]
        if not need or not all(n in fresh for n in need):continue
        for j,op in enumerate(OPS):
            val=[]
            if u in monitored:val.append(fresh[u]["out",v,op])
            if v in monitored:val.append(fresh[v]["in",u,op])
            x[k,j]=sum(val)/len(val)
    return x
