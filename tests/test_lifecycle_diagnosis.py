import unittest
import numpy as np
from ss7lab.memory_lifecycle import AllocationLedger
from ss7lab.memory_faults import MemoryPool,extend_memory_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.route_faults import extend_route_schedule
from ss7lab.network import Topology,Engine
from ss7lab.simulator import schedule,Episode
from ss7lab.lifecycle_diagnosis import TRAIN,CAL,TEST

class LifecycleTests(unittest.TestCase):
    def test_partial_free_and_late_free(self):
        l=AllocationLedger(1,{1:100.},sample=1.)
        k=l.allocate(1,0.,10.)
        l.free(1,k,8.)
        self.assertAlmostEqual(l.observe(1,59.)[1],0.)
        self.assertAlmostEqual(l.observe(1,60.)[1],.02)
        self.assertAlmostEqual(l.observe(1,120.)[2],.02)
        l.free(1,k,2.)
        self.assertEqual(l.observe(1,121.),(0.,0.,0.,0.))
        self.assertAlmostEqual(l.metrics()["sampled_live_mib"],0.)
    def test_pool_repair(self):
        t=Topology(9);e=Engine(t,9);m=MemoryPool(e,9,lifecycle=True);n=t.monitored[-1]
        m.ledger.sample=1.
        x=Episode(1,"memory_leak",n,0,1,.045)
        m.begin(0,[x]);self.assertTrue(m.admit(n,10))
        e.run(100.);self.assertAlmostEqual(m.ledger.observe(n,120.)[2],.45/m.capacity[n])
        m.begin(1,[]);self.assertAlmostEqual(m.ledger.metrics()["sampled_live_mib"],0.)
    def test_schedule(self):
        for seed in TRAIN+CAL+TEST:
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=extend_schedule(t,e,fault_schedule(t,e,720,seed,Episode),720,seed,Episode)
            f=extend_memory_schedule(t,e,f,720,seed,Episode)
            f=extend_route_schedule(t,e,f,720,seed,Episode)
            self.assertEqual(sum(x.kind=="memory_leak" for x in f),12)
            self.assertEqual(sum(x.kind=="route_fault" for x in f),8)
