import unittest
import numpy as np
import pandas as pd
from ss7lab.report_consistency import evidence,REPORT,TEST
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule
from ss7lab.route_faults import extend_route_schedule
from ss7lab.report_fault import extend_report_schedule

class ConsistencyTests(unittest.TestCase):
    def data(self):
        d=pd.DataFrame(dict(seed=[1]*6,nid=[1]*6,t=range(6),
            kie_received=[1]*6,kie_age=[0]*6,health_proc_valid=[1]*6,
            health_proc_messages=np.log1p([100,110,130,100,150,190])))
        for c in REPORT:d[c]=1.
        return d
    def test_repeat_and_change(self):
        d=self.data();av,p=evidence(d,3,.1)
        self.assertEqual(av.tolist(),[False,False,True,True,True,True])
        self.assertEqual(p.tolist(),[False,False,True,True,True,True])
        d.health_proc_messages=np.log1p(100)
        self.assertFalse(evidence(d,3,.1)[1].any())
    def test_gap_and_stale(self):
        d=self.data();d.loc[2,"kie_received"]=0
        self.assertEqual(evidence(d,3,.1)[1].tolist(),[False,False,False,False,False,True])
        d=self.data();d.loc[2,"health_proc_valid"]=0
        self.assertEqual(evidence(d,3,.1)[1].tolist(),[False,False,False,False,False,True])
        d=self.data();d.loc[2:, "t"]+=2
        self.assertEqual(evidence(d,3,.1)[1].tolist(),[False,False,False,False,True,True])
    def test_changed_report_and_causal_prefix(self):
        d=self.data();d.loc[2,REPORT[0]]=2.
        self.assertEqual(evidence(d,3,.1)[1].tolist(),[False,False,False,False,False,True])
        for w in (3,4,5,6):
            a,p=evidence(d,w,.1)
            for n in range(1,len(d)+1):
                aa,pp=evidence(d.iloc[:n],w,.1)
                np.testing.assert_array_equal(a[:n],aa)
                np.testing.assert_array_equal(p[:n],pp)
        d=self.data().sample(frac=1,random_state=42)
        np.testing.assert_array_equal(evidence(d,3,.1)[1],d.t.ge(2))
    def test_schedule(self):
        for seed in TEST:
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=extend_schedule(t,e,fault_schedule(t,e,720,seed,Episode),720,seed,Episode)
            f=extend_memory_schedule(t,e,f,720,seed,Episode)
            f=extend_route_schedule(t,e,f,720,seed,Episode)
            g=extend_report_schedule(t,e,f,720,seed,Episode)
            self.assertEqual(len(g)-len(f),8)
