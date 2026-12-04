import unittest
import numpy as np
import pandas as pd
from ss7lab.robust_incidents import TRAIN,CAL,TEST,CONDITIONS,profile,condition_for,PRIMARY_BUDGET,TOTAL_BUDGET
from ss7lab.incident_allocation import constraints
from ss7lab.network import Topology
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule
from ss7lab.route_faults import extend_route_schedule

class RobustTests(unittest.TestCase):
    def test_strata(self):
        for g in (TRAIN,CAL):
            self.assertEqual(len({(profile(s),condition_for(s)) for s in g}),6)
        self.assertEqual(len({(profile(s),c) for s in TEST for c in CONDITIONS}),6)
    def test_budget(self):
        d=pd.DataFrame(dict(seed=[1]*1000,attack=["normal"]*1000,fault=["none"]*1000))
        self.assertEqual(constraints(d,())[0][-1],10)
        self.assertEqual(constraints(d,(),PRIMARY_BUDGET)[0][-1],7)
        self.assertEqual(constraints(d,(),TOTAL_BUDGET)[0][-1],8)
    def test_schedule(self):
        for seed in TRAIN+CAL+TEST:
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=extend_schedule(t,e,fault_schedule(t,e,720,seed,Episode),720,seed,Episode)
            f=extend_memory_schedule(t,e,f,720,seed,Episode)
            f=extend_route_schedule(t,e,f,720,seed,Episode)
            self.assertEqual(sum(x.kind=="memory_leak" for x in f),12)
            self.assertEqual(sum(x.kind=="route_fault" for x in f),8)
