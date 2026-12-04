import unittest
import numpy as np
from ss7lab.network import Topology,Engine
from ss7lab.simulator import Episode,schedule
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.fault_observations import HealthObserver
from ss7lab.fault_diagnosis_health import TRAIN,CAL,TEST

class HealthTests(unittest.TestCase):
    def test_schedule(self):
        for seed in TRAIN+CAL+TEST:
            t=Topology(seed)
            old=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            faults=fault_schedule(t,old,720,seed,Episode)
            self.assertEqual(len([x for x in faults if x.mode=="overlap"]),6)
            self.assertEqual(len([x for x in faults if x.mode=="standalone"]),16)
    def test_direct_probe(self):
        t=Topology(99);e=Engine(t,99);h=HealthObserver(e,99)
        n=t.monitored[-1];p=min(t.adj[n])
        e.failed=frozenset(((n,p),(p,n)))
        for u,v in ((n,p),(p,n)):
            for at in (2.,12.,22.):e.at(at,h.send,0,u,v)
        e.run(30.)
        h.close(0,[Episode(0,"link_failure",n,0,1,1.)])
        r=next(x for x in h.edge_rows if (x["u"],x["v"])==tuple(sorted((n,p))))
        self.assertEqual((r["available"],r["alarm"],r["failed"]),(1,1,1))
        self.assertEqual(h.features(n)["health_probe_min_success"],0.)
    def test_missing_is_unknown(self):
        t=Topology(9);e=Engine(t,9);h=HealthObserver(e,9)
        h.close(0,[])
        self.assertTrue(all(not r["available"] and not r["alarm"] for r in h.edge_rows))
        self.assertTrue(np.isnan(h.features(t.monitored[0])["health_probe_min_success"]))
