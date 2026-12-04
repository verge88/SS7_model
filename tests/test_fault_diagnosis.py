import unittest
import numpy as np
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.fault_diagnosis import cut,TRAIN,CAL,TEST

class FaultTests(unittest.TestCase):
    def test_schedule(self):
        for seed in TRAIN+CAL+TEST:
            t=Topology(seed)
            audit=[]
            old=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=audit)
            self.assertEqual(len(old),80)
            for k in ("sms_interception","location_tracking","signalling_dos","irsf"):
                self.assertEqual(sum(e.kind==k for e in old),8)
            for role in ("SP","STP","SCP","IGW"):
                for mode in ("truthful","partial","adaptive"):
                    self.assertEqual(sum(e.kind=="compromise" and t.nodes[e.node].role==role and e.mode==mode for e in old),2)
            for n in t.monitored:
                spans=sorted((e.start,e.stop) for e in old if e.node==n)
                self.assertTrue(all(b+2<=c for (_,b),(c,_) in zip(spans,spans[1:])))
            # The original schedule remains byte-for-byte identical where feasible.
            try:
                original=schedule(t,np.random.default_rng(seed+200000),720)
            except RuntimeError as err:
                self.assertEqual(str(err),"episode placement")
                self.assertTrue(audit)
            else:
                self.assertEqual(old,original)
                self.assertFalse(audit)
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
