import unittest
import numpy as np
import pandas as pd
from ss7lab.selective_diagnosis import recent_evidence,resolve,REPORT,TEST,post_mask
from ss7lab.partial_report_consistency import evidence
from ss7lab.hybrid_incidents import HEADS
from ss7lab.report_fault import extend_report_schedule
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule
from ss7lab.route_faults import extend_route_schedule

class SelectiveTests(unittest.TestCase):
    def test_recent(self):
        d=pd.DataFrame(dict(seed=[1]*10,nid=[1]*10,t=range(10),kie_received=1,kie_age=0,
            health_proc_valid=1,health_proc_messages=np.log1p([100,140]*5)))
        for c in REPORT:d[c]=[1,1,2,2,3,3,4,5,6,7]
        _,a=evidence(d,5,2,.1);_,b=recent_evidence(d,5,2,.1)
        self.assertTrue(a[7]);self.assertFalse(b[7])
        self.assertTrue(b[5]);self.assertTrue(b[6])
        self.assertFalse((b&~a).any())
        for n in range(1,len(d)+1):
            np.testing.assert_array_equal(b[:n],recent_evidence(d.iloc[:n],5,2,.1)[1])
    def test_abstain(self):
        p={h:np.zeros(6,bool) for h in HEADS}
        p["compromise"][[1,2,3,4]]=True
        p["memory_leak"][[2,4]]=True
        p["sms_interception"][3]=True
        state=np.array([0,2,3,2,3,0])
        warn=np.array([1,1,1,1,0,0],bool)
        q,z,h=resolve(p,state,warn,True)
        self.assertEqual(z.tolist(),[4,4,1,2,3,0])
        self.assertEqual(h.tolist(),[False,True,True,True,False,False])
        self.assertTrue(p["compromise"][1]);self.assertFalse(q["compromise"][1])
        np.testing.assert_array_equal(q["memory_leak"],p["memory_leak"])
    def test_post(self):
        d=pd.DataFrame(dict(seed=1,nid=1,t=range(12),fault=["none"]*2+["report_freeze"]*3+["none"]*7,
            fault_episode=[-1]*2+[1]*3+[-1]*7))
        self.assertEqual(np.flatnonzero(post_mask(d)).tolist(),[5,6,7,8,9])
    def test_schedule(self):
        for seed in TEST:
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=extend_schedule(t,e,fault_schedule(t,e,720,seed,Episode),720,seed,Episode)
            f=extend_memory_schedule(t,e,f,720,seed,Episode)
            f=extend_route_schedule(t,e,f,720,seed,Episode)
            self.assertEqual(len(extend_report_schedule(t,e,f,720,seed,Episode,mode="partial"))-len(f),8)
