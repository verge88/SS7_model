import unittest
import pandas as pd
import numpy as np
from ss7lab.link_evidence import observe,burst_mask,UNKNOWN,REACHABLE,UNREACHABLE,TEST
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule
from ss7lab.route_faults import extend_route_schedule

class LinkEvidenceTests(unittest.TestCase):
    def data(self):
        return pd.DataFrame(dict(seed=[1]*6,u=[1]*6,v=[2]*6,t=[0,1,2,3,5,6],
            sent_uv=[3,3,0,3,3,3],ok_uv=[2,0,0,0,0,0],
            sent_vu=[3,3,0,3,3,3],ok_vu=[1,0,0,0,0,0]))
    def test_missing_and_gaps(self):
        q=observe(self.data())
        self.assertEqual(q.state.tolist(),[REACHABLE,UNREACHABLE,UNKNOWN,UNREACHABLE,UNREACHABLE,UNREACHABLE])
        self.assertEqual(q.confirmed.tolist(),[False,False,False,True,False,True])
    def test_directional_ambiguity(self):
        d=self.data();d.loc[1,"ok_uv"]=1
        self.assertEqual(observe(d).state.iloc[1],UNKNOWN)
    def test_label_independence_and_prefix(self):
        d=self.data();q=observe(d)
        d["failed"]=1
        pd.testing.assert_frame_equal(q,observe(d).drop(columns="failed"))
        pd.testing.assert_frame_equal(q.iloc[:4].reset_index(drop=True),observe(self.data().iloc[:4]))
    def test_mask(self):
        d=pd.concat([self.data().iloc[:1]]*700,ignore_index=True);d["t"]=range(700)
        x=burst_mask(d);self.assertGreater(int(x.extra_missing.sum()),0)
        self.assertTrue((observe(x).state[x.extra_missing]==UNKNOWN).all())
        pd.testing.assert_frame_equal(x,burst_mask(d))
    def test_schedule(self):
        for seed in TEST:
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=extend_schedule(t,e,fault_schedule(t,e,720,seed,Episode),720,seed,Episode)
            f=extend_memory_schedule(t,e,f,720,seed,Episode)
            f=extend_route_schedule(t,e,f,720,seed,Episode)
            self.assertEqual(sum(x.kind=="route_fault" for x in f),8)
            self.assertEqual(sum(x.kind=="memory_leak" for x in f),12)
