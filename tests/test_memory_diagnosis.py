import unittest
import numpy as np
from ss7lab.network import Topology,Engine
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule,MemoryPool
from ss7lab.memory_diagnosis import TRAIN,CAL,TEST

class MemoryTests(unittest.TestCase):
    def test_schedule(self):
        for seed in TRAIN+CAL+TEST:
            t=Topology(seed);eps=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            old=extend_schedule(t,eps,fault_schedule(t,eps,720,seed,Episode),720,seed,Episode)
            new=extend_memory_schedule(t,eps,old,720,seed,Episode)
            self.assertEqual(new[:len(old)],old)
            self.assertEqual(sum(x.kind=="memory_leak" for x in new),12)
            self.assertEqual(sum(x.kind=="memory_leak" and x.mode=="overlap" for x in new),4)
    def test_retention_and_repair(self):
        t=Topology(9);e=Engine(t,9);m=MemoryPool(e,9);n=t.monitored[-1]
        x=Episode(1,"memory_leak",n,0,1,.045)
        m.begin(0,[x]);self.assertTrue(m.admit(n,10))
        self.assertAlmostEqual(m.retained[n],.45)
        e.run(1.);self.assertAlmostEqual(m.transient[n],0.)
        m.cache[n]=m.capacity[n]
        self.assertFalse(m.admit(n,1));self.assertEqual(m.observe(n)[2],1)
        m.begin(1,[]);self.assertEqual(m.retained[n],0.)
        self.assertEqual(m.metrics()["idealized_cleanups"],1)
    def test_forwarding_rejected(self):
        t=Topology(9);e=Engine(t,9);m=MemoryPool(e,9);e.memory_pool=m
        n=t.monitored[-1];v=min(t.adj[n]);m.cache[n]=m.capacity[n]
        result=[];e._hop((n,v),0,"sms",1,64,result.append,"data")
        self.assertEqual(result,[False]);self.assertEqual(m.total_rejected,1)
