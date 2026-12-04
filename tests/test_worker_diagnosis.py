import unittest
import numpy as np
from ss7lab.network import Topology,Engine
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule,blocked_windows
from ss7lab.fault_observations import HealthObserver
from ss7lab.worker_diagnosis import TRAIN,CAL,TEST

class WorkerTests(unittest.TestCase):
    def test_schedule(self):
        for seed in TRAIN+CAL+TEST:
            t=Topology(seed);eps=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            old=fault_schedule(t,eps,720,seed,Episode)
            new=extend_schedule(t,eps,old,720,seed,Episode)
            self.assertEqual(new[:len(old)],old)
            self.assertEqual(sum(x.kind=="worker_outage" for x in new),12)
            self.assertEqual(sum(x.kind=="worker_outage" and x.mode=="overlap" for x in new),4)
    def test_gate_and_watchdog(self):
        t=Topology(9);e=Engine(t,9);h=HealthObserver(e,9,worker_watchdog=True)
        n=t.monitored[-1];v=min(t.adj[n]);e.worker_blocked={n:(0.,30.)}
        result=[]
        e._hop((n,v),0,"sms",1,64,result.append,"data")
        self.assertEqual(result,[False])
        h.worker_probe(0,n);self.assertEqual(h.worker_records[0,n],[0])
        e.now=30.;self.assertTrue(e.worker_available(n))
        h.worker_probe(1,n);self.assertEqual(h.worker_records[1,n],[1])
    def test_blocked(self):
        x=Episode(1,"worker_outage",1,0,1,.65)
        a,b=blocked_windows(0,[],[x],42)[1]
        self.assertAlmostEqual(b-a,19.5)
        self.assertTrue(0<=a<b<=30)
