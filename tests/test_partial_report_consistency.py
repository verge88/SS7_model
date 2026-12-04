import unittest
from collections import Counter
import numpy as np
import pandas as pd
from ss7lab.report_fault import ReportCache,extend_report_schedule
from ss7lab.partial_report_consistency import evidence,REPORT,TEST
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule
from ss7lab.route_faults import extend_route_schedule

class PartialReportTests(unittest.TestCase):
    def test_partial(self):
        c=ReportCache();p=("proc","messages");x=("in",2,"sms");y=("proc","queue_us")
        c.publish({1:Counter({p:10,x:20,y:4})},set())
        z=c.publish({1:Counter({p:12,x:24})},{1},partial=True)[1]
        self.assertEqual(z,Counter({p:10,x:24,y:4}))
        self.assertEqual(c.publish({1:Counter({p:15,x:25})},set())[1],Counter({p:15,x:25}))
    def test_pairs_and_gaps(self):
        d=pd.DataFrame(dict(seed=[1]*8,nid=[1]*8,t=range(8),kie_received=1,kie_age=0,
            health_proc_valid=1,health_proc_messages=np.log1p([100,140,100,140,100,140,100,140])))
        for c in REPORT:d[c]=[1,1,2,2,3,3,4,4]
        a,p=evidence(d,5,2,.1)
        self.assertEqual(p.tolist(),[False]*5+[True]*3)
        for n in range(1,len(d)+1):
            aa,pp=evidence(d.iloc[:n],5,2,.1)
            np.testing.assert_array_equal(a[:n],aa);np.testing.assert_array_equal(p[:n],pp)
        d.loc[5,"health_proc_valid"]=0
        self.assertFalse(evidence(d,5,2,.1)[1][5:7].any())
        d.loc[5,"health_proc_valid"]=1;d.loc[5:,"t"]+=1
        self.assertFalse(evidence(d,5,2,.1)[1].any())
    def test_schedule(self):
        for seed in TEST:
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=extend_schedule(t,e,fault_schedule(t,e,720,seed,Episode),720,seed,Episode)
            f=extend_memory_schedule(t,e,f,720,seed,Episode)
            f=extend_route_schedule(t,e,f,720,seed,Episode)
            a,b=[extend_report_schedule(t,e,f,720,seed,Episode,mode=m) for m in ("partial","intermittent")]
            self.assertEqual(len(a)-len(f),8)
            self.assertEqual([(x.id,x.node,x.start,x.stop) for x in a],[(x.id,x.node,x.start,x.stop) for x in b])
