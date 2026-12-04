import unittest
from collections import Counter
import numpy as np
from ss7lab.report_fault import ReportCache,extend_report_schedule
from ss7lab.unseen_report_fault import TEST
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule
from ss7lab.route_faults import extend_route_schedule

class ReportFaultTests(unittest.TestCase):
    def test_freeze_and_recovery(self):
        c=ReportCache()
        a={1:Counter(a=10),2:Counter(a=20)}
        self.assertEqual(c.publish(a,set()),a)
        a[1]["a"]=999
        b=c.publish({1:Counter(a=11),2:Counter(a=21)},{1})
        self.assertEqual(b[1]["a"],10);self.assertEqual(b[2]["a"],21)
        b[1]["a"]=888
        self.assertEqual(c.publish({1:Counter(a=12),2:Counter(a=22)},{1})[1]["a"],10)
        self.assertEqual(c.publish({1:Counter(a=13),2:Counter(a=23)},set())[1]["a"],13)
        self.assertEqual(c.metrics(),dict(frozen_snapshots=2,changed_snapshots=2))
    def test_schedule(self):
        for seed in TEST:
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=extend_schedule(t,e,fault_schedule(t,e,720,seed,Episode),720,seed,Episode)
            f=extend_memory_schedule(t,e,f,720,seed,Episode)
            f=extend_route_schedule(t,e,f,720,seed,Episode)
            g=extend_report_schedule(t,e,f,720,seed,Episode)
            self.assertEqual(g[:len(f)],f)
            self.assertEqual(len(g)-len(f),8)
            for x in g[len(f):]:
                self.assertEqual(x.kind,"report_freeze")
                self.assertTrue(all(x.node!=y.node or x.stop+2<=y.start or x.start>=y.stop+2 for y in e+f))
            for role in ("SP","STP","SCP","IGW"):
                self.assertEqual(sum(t.nodes[x.node].role==role for x in g[len(f):]),2)
