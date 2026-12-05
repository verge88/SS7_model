import unittest
from ss7lab.integrated_diagnosis import TEST
from ss7lab.report_fault import extend_report_schedule
from ss7lab.service_policy import extend_policy_schedule
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule
from ss7lab.route_faults import extend_route_schedule
import numpy as np

class IntegratedTests(unittest.TestCase):
    def test_schedule(self):
        for seed in TEST:
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=extend_schedule(t,e,fault_schedule(t,e,720,seed,Episode),720,seed,Episode)
            f=extend_memory_schedule(t,e,f,720,seed,Episode)
            f=extend_route_schedule(t,e,f,720,seed,Episode)
            a=extend_report_schedule(t,e,f,720,seed,Episode,mode="partial")
            b=extend_report_schedule(t,e,f,720,seed,Episode,mode="partial",mixed=True)
            self.assertEqual(a,b[:len(a)])
            self.assertEqual(len(b)-len(a),4)
            for x in b[len(a):]:
                self.assertEqual(x.stop-x.start,12)
                self.assertTrue(any(y.kind=="compromise" and x.node==y.node and y.start<=x.start and x.stop<=y.stop for y in e))
                self.assertTrue(all(x.node!=y.node or x.stop+2<=y.start or x.start>=y.stop+2 for y in a))
            self.assertEqual({t.nodes[x.node].role for x in b[len(a):]},{"SP","STP","SCP","IGW"})
            c=extend_policy_schedule(t,e,b,720,seed,Episode)
            self.assertEqual(len(c)-len(b),8)
            self.assertEqual(c[:len(b)],b)
