import unittest
import numpy as np
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule
from ss7lab.route_faults import extend_route_schedule
from ss7lab.hybrid_incidents import TRAIN,CAL,TEST,profile

class HybridIncidentTests(unittest.TestCase):
    def test_schedule(self):
        for seed in TRAIN+CAL+TEST:
            t=Topology(seed);eps=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=extend_schedule(t,eps,fault_schedule(t,eps,720,seed,Episode),720,seed,Episode)
            f=extend_memory_schedule(t,eps,f,720,seed,Episode)
            f=extend_route_schedule(t,eps,f,720,seed,Episode)
            self.assertEqual(len(eps),80)
            self.assertEqual(sum(x.kind=="route_fault" for x in f),8)
            self.assertEqual(sum(x.kind=="memory_leak" for x in f),12)
            self.assertEqual(sum(x.kind=="worker_outage" for x in f),12)
    def test_profiles(self):
        for group in (TRAIN,CAL,TEST):
            self.assertEqual(set(map(profile,group)),{"moderate","busy","peak"})
