import unittest
import numpy as np
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.fault_diagnosis import cut

class FaultTests(unittest.TestCase):
    def test_schedule(self):
        for seed in range(81001,81005):
            t=Topology(seed)
            old=schedule(t,np.random.default_rng(seed+200000),720)
            faults=fault_schedule(t,old,720,seed,Episode)
            self.assertEqual(faults,fault_schedule(t,old,720,seed,Episode))
            self.assertEqual(len([x for x in faults if x.mode=="overlap"]),6)
            self.assertEqual(len([x for x in faults if x.mode=="standalone"]),16)
            for x in faults:
                if x.mode=="overlap":
                    self.assertTrue(any(e.kind=="compromise" and e.node==x.node and
                        e.start<=x.start<x.stop<=e.stop and e.severity==x.severity for e in old))
                if x.mode=="standalone":
                    self.assertFalse(any(e.node==x.node and e.start<x.stop and x.start<e.stop for e in old))
    def test_ties(self):
        a=np.r_[np.zeros(98),np.ones(2)]
        self.assertLessEqual((a>cut(a)).mean(),.01)
