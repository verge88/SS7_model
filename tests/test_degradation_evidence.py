import unittest
import numpy as np
import pandas as pd
from ss7lab.degradation_evidence import target,available,calibrate,TEST
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule
from ss7lab.route_faults import extend_route_schedule

class DegradationTests(unittest.TestCase):
    def test_schedule(self):
        for seed in TEST:
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=extend_schedule(t,e,fault_schedule(t,e,720,seed,Episode),720,seed,Episode)
            f=extend_memory_schedule(t,e,f,720,seed,Episode)
            f=extend_route_schedule(t,e,f,720,seed,Episode)
            self.assertEqual(len(e),80)
            self.assertEqual(sum(x.kind=="route_fault" for x in f),8)
    def test_joint_budget(self):
        d=pd.DataFrame(dict(seed=[1]*1000,attack=["normal"]*900+["compromise"]*100,
            fault=["none"]*1000))
        state=np.zeros(1000,int);state[:8]=4
        s=np.linspace(.01,.99,1000);th=calibrate(d,s,state)
        self.assertLessEqual(((state!=0)|(s>th))[:900].sum(),9)
        self.assertTrue((s[900:]>th).any())
    def test_union_target_and_missing(self):
        d=pd.DataFrame(dict(attack=["normal","compromise","normal","compromise"],
            fault=["none","none","processor_fault","processor_fault"],
            health_proc_valid=[1,1,0,1],health_proc_messages=[1,1,1,0],
            health_proc_busy_per_message=[1,2,np.nan,1],health_proc_queue_per_message=[0,0,np.nan,0]))
        self.assertEqual(target(d).tolist(),[False,True,True,True])
        self.assertEqual(available(d).tolist(),[True,True,False,False])
