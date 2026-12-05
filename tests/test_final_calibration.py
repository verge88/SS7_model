import unittest
import numpy as np
import pandas as pd
from ss7lab.final_calibration import CAL,TEST,cal_condition,profile,lifetime,decide,paired_stats
from ss7lab import incident_allocation as A
from ss7lab import hybrid_incidents as V8
from ss7lab import incident_diagnosis as V3
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule
from ss7lab.route_faults import extend_route_schedule
from ss7lab.report_fault import extend_report_schedule
from ss7lab.service_policy import extend_policy_schedule

class FinalCalibrationTests(unittest.TestCase):
    def test_strata(self):
        self.assertEqual(len({(profile(s),lifetime(s),cal_condition(s)) for s in CAL}),12)
        for i in range(6):
            self.assertEqual((profile(TEST[i]),lifetime(TEST[i])),(profile(TEST[i+6]),lifetime(TEST[i+6])))
    def test_fixed_union(self):
        n=1000
        data=[dict(seed=1,nid=1,t=i,attack="normal",fault="none",episode=-1,fault_episode=-1) for i in range(n)]
        for j,h in enumerate(V8.HEADS[:-1]):
            for k in range(4):
                data.append(dict(seed=1,nid=1,t=len(data),attack=h if h in V3.ATTACKS else "normal",
                    fault=h if h in V8.CAUSES else "none",episode=j if h in V3.ATTACKS else -1,
                    fault_episode=j if h in V8.CAUSES else -1))
        d=pd.DataFrame(data);s={h:np.zeros(len(d)) for h in V8.HEADS}
        for h in V8.HEADS[:-1]:s[h][V3.target(d,h)]=.9
        s["any"][0:20]=np.linspace(.1,.8,20)
        s["any"][n:]=.9
        fixed=np.zeros(len(d),bool);fixed[:6]=True
        cuts,_=A.choose(d,s,{h:1. for h in V8.HEADS},V8.CAUSES,budget=.007,fixed=fixed)
        q,z,ex=decide(s,cuts,np.full(len(d),-1.),1.,fixed)
        self.assertLessEqual(int((z[:n]!=0).sum()),7)
        self.assertTrue((z[:6]!=0).all())
        for h in V8.HEADS[:-1]:self.assertTrue(q[h][V3.target(d,h)].all())
        fixed[6:9]=True
        with self.assertRaises(AssertionError):
            A.choose(d,s,{h:1. for h in V8.HEADS},V8.CAUSES,budget=.007,fixed=fixed)
    def test_paired_stats_identity(self):
        d=dict(by_seed={str(s):dict(any_alert=dict(tp=8,fn=2,fp=1,tn=99)) for s in TEST},
            by_seed_attack_episodes={str(s):dict(total=10,detected=8) for s in TEST})
        r=paired_stats(dict(original=d,joint=d))
        for x in r.values():
            self.assertEqual(x["delta"],0)
            self.assertEqual(x["paired_ci95"],[0.,0.])
    def test_schedule(self):
        for seed in CAL+TEST:
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=extend_schedule(t,e,fault_schedule(t,e,720,seed,Episode),720,seed,Episode)
            f=extend_memory_schedule(t,e,f,720,seed,Episode)
            f=extend_route_schedule(t,e,f,720,seed,Episode)
            g=extend_report_schedule(t,e,f,720,seed,Episode,mode="partial",mixed=True)
            self.assertEqual(len(g)-len(f),12)
            h=extend_policy_schedule(t,e,g,720,seed,Episode)
            self.assertEqual(len(h)-len(g),8)
