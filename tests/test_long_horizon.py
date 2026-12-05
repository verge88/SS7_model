import unittest
from collections import Counter
import numpy as np
from ss7lab.long_horizon import TEST24,TEST48,TEST,profile,lifetime,duration,add_conf,rates
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule
from ss7lab.route_faults import extend_route_schedule
from ss7lab.report_fault import extend_report_schedule
from ss7lab.service_policy import extend_policy_schedule

class LongHorizonTests(unittest.TestCase):
    def test_strata(self):
        for seeds,h,count in ((TEST24,24,4),(TEST48,48,1)):
            self.assertEqual(len(seeds),6*count)
            self.assertEqual(set(Counter((profile(s),lifetime(s)) for s in seeds).values()),{count})
            self.assertTrue(all(duration(s)==h for s in seeds))
        self.assertEqual(sum(2*duration(s) for s in TEST),1728)
    def test_pool_counts(self):
        self.assertEqual(add_conf([dict(tp=2,fn=1,fp=2,tn=99),dict(tp=3,fn=4,fp=0,tn=99)]),dict(tp=5,fn=5,fp=2,tn=198))
        self.assertEqual(rates(dict(tp=5,fn=5,fp=2,tn=198)),dict(recall=.5,fpr=.01))
    def test_schedule(self):
        for seed in TEST:
            w=duration(seed)*120
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),w,placement_fallback=[])
            f=extend_schedule(t,e,fault_schedule(t,e,w,seed,Episode),w,seed,Episode)
            f=extend_memory_schedule(t,e,f,w,seed,Episode)
            f=extend_route_schedule(t,e,f,w,seed,Episode)
            g=extend_report_schedule(t,e,f,w,seed,Episode,mode="partial",mixed=True)
            h=extend_policy_schedule(t,e,g,w,seed,Episode)
            self.assertEqual(len(g)-len(f),12);self.assertEqual(len(h)-len(g),8)
            self.assertEqual(h[:len(f)],f)
            self.assertTrue(all(80<=x.start<x.stop<=w for x in h))
