import unittest
import numpy as np
from ss7lab.network import Topology,Engine
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule
from ss7lab.route_faults import extend_route_schedule,RouteTable
from ss7lab.route_diagnosis import TRAIN,CAL,TEST

class RouteTests(unittest.TestCase):
    def test_schedule(self):
        for seed in TRAIN+CAL+TEST:
            t=Topology(seed);eps=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            old=extend_schedule(t,eps,fault_schedule(t,eps,720,seed,Episode),720,seed,Episode)
            old=extend_memory_schedule(t,eps,old,720,seed,Episode)
            new=extend_route_schedule(t,eps,old,720,seed,Episode)
            self.assertEqual(new[:len(old)],old)
            self.assertEqual(sum(x.kind=="route_fault" for x in new),8)
            self.assertEqual(sum(x.kind=="route_fault" and x.mode=="overlap" for x in new),2)
    def test_authorized_and_erroneous(self):
        t=Topology(9);e=Engine(t,9);r=RouteTable(e,9);n=r.nodes[0]
        r.begin(0,[Episode(0,"maintenance",n,0,1,.5)],[])
        self.assertEqual(r.observe(n,[0,1,2],True)[1],0.)
        self.assertAlmostEqual(r.observe(n,[0,1,2],True)[2],1/3)
        r.begin(1,[],[Episode(1,"route_fault",n,1,2,2.)])
        self.assertAlmostEqual(r.observe(n,[0,1,2],True)[1],2/3)
        self.assertTrue(np.isnan(r.observe(n,[],False)[1]))
        r.begin(2,[],[])
        self.assertEqual(r.observe(n,[0,1,2],True)[1],0.)
    def test_actual_rejection(self):
        t=Topology(9);e=Engine(t,9);r=RouteTable(e,9);e.route_table=r
        n=r.nodes[0];v=min(t.adj[n])
        r.installed[n]=frozenset()
        done=[];e._hop((n,v),0,"sms",1,64,done.append,"data")
        self.assertEqual(done,[False]);self.assertEqual(r.metrics()["rejected"],1)
        self.assertEqual(r.observe(n,[0,1],True)[5],1.)
