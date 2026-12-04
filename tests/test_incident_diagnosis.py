import unittest
import numpy as np
import pandas as pd
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.incident_diagnosis import TRAIN,CAL,TEST,edge_features,calibrate,decisions

class IncidentTests(unittest.TestCase):
    def test_schedule(self):
        for seed in TRAIN+CAL+TEST:
            t=Topology(seed)
            old=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            self.assertEqual(len(old),80)
            faults=fault_schedule(t,old,720,seed,Episode)
            self.assertEqual(sum(x.mode=="overlap" for x in faults),6)
            self.assertEqual(sum(x.mode=="standalone" for x in faults),16)
    def test_edge_truth_excluded(self):
        e=pd.DataFrame(dict(seed=[1,1],t=[0,0],u=[1,1],v=[2,3],available=[1,0],alarm=[1,0],failed=[0,1]))
        a=edge_features(e)
        e["failed"]=1-e.failed
        pd.testing.assert_frame_equal(a,edge_features(e))
        q=a[a.nid==1].iloc[0]
        self.assertEqual(q.health_edge_down,1)
        self.assertEqual(q.health_edge_coverage,.5)
    def test_joint_budget(self):
        rng=np.random.default_rng(42)
        d=pd.DataFrame(dict(seed=np.repeat([1,2],1000),attack=np.tile(np.repeat(["normal","compromise"],500),2),
            fault=np.tile(np.repeat(["none","link_failure","none","processor_fault"],250),2)))
        h=("compromise","sms_interception")
        s={k:rng.random(len(d)) for k in h+("link_failure","processor_fault","any")}
        cut=calibrate(d,s,h);p,state=decisions(s,cut,h)
        for seed in (1,2):
            ix=d.seed.eq(seed)&d.attack.eq("normal")&d.fault.eq("none")
            self.assertLessEqual((state[ix]!=0).mean(),.01)
