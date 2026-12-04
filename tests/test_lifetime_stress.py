import unittest
import numpy as np
from ss7lab.memory_faults import legitimate_delay,extend_memory_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.route_faults import extend_route_schedule
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.lifetime_stress import TEST,augment_decision

class LifetimeStressTests(unittest.TestCase):
    def test_paired_delay(self):
        a=np.random.default_rng(42);b=np.random.default_rng(42);old=np.random.default_rng(42)
        x=np.array([legitimate_delay(a,"standard") for _ in range(50000)])
        y=np.array([legitimate_delay(b,"long_tail") for _ in range(50000)])
        z=np.array([float(old.uniform(15.,95.)) if old.random()<.005 else .25 for _ in range(50000)])
        np.testing.assert_array_equal(x,z)
        np.testing.assert_array_equal(x>.25,y>.25)
        self.assertEqual(a.random(),b.random())
        self.assertLessEqual(x.max(),95.)
        self.assertGreater((y>=120.).sum(),0)
        self.assertLessEqual(y.max(),900.)
    def test_no_cause_change(self):
        state=np.array([0,1,2,3,4,0]);p={"any":np.array([0,0,0,0,1,0],bool),
            "compromise":np.array([0,0,1,1,0,0],bool)}
        evidence=np.array([1,1,1,1,0,0],bool)
        q,s=augment_decision(p,state,evidence)
        self.assertEqual(s.tolist(),[4,1,2,3,4,0])
        np.testing.assert_array_equal(p["compromise"],q["compromise"])
    def test_schedule(self):
        for seed in TEST:
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=extend_schedule(t,e,fault_schedule(t,e,720,seed,Episode),720,seed,Episode)
            f=extend_memory_schedule(t,e,f,720,seed,Episode)
            f=extend_route_schedule(t,e,f,720,seed,Episode)
            self.assertEqual(sum(x.kind=="memory_leak" for x in f),12)
            self.assertEqual(sum(x.kind=="route_fault" for x in f),8)
