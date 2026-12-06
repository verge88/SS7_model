"""Direct single-collector control used in the SS7 architecture ablations."""
from .monitor import Hierarchy


class FlatMonitor(Hierarchy):
    """One direct collector at an existing STP; no regional relay.
    Keep the KIE format/authentication and link transport exactly as before.
    The collector's own observation uses a local (zero-hop) exchange.
    Keep the same 5-ms final handoff to the coordinator as the full arm.
    """
    def poll(self,epoch,claimed):
        self.fresh={};self.rtt={};self.local=claimed
        m=self.e.topo.masters[(self.seed%100-1)%3]
        for n in self.e.topo.monitored:
            self.issued+=1
            self.e.at(self.e.now+.002*n,self._request,n,m,epoch,claimed[n])
