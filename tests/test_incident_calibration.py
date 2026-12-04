import unittest
import numpy as np
import pandas as pd
from ss7lab.incident_calibration import HEADS,TEST,choose,report_constraints
from ss7lab.incident_diagnosis import ATTACKS,CAUSES
from ss7lab.simulator import schedule,Episode
from ss7lab.network import Topology
from ss7lab.fault_scenarios import fault_schedule

class CalibrationTests(unittest.TestCase):
    def test_schedule(self):
        for seed in TEST:
            t=Topology(seed)
            old=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            self.assertEqual(len(old),80)
            faults=fault_schedule(t,old,720,seed,Episode)
            self.assertEqual(sum(x.mode=="overlap" for x in faults),6)
            self.assertEqual(sum(x.mode=="standalone" for x in faults),16)
    def test_joint_nonuniform(self):
        rows=[]
        kinds=[("normal","none")]*8+[(a,"none") for a in ATTACKS]+[("normal",f) for f in CAUSES]
        for seed in (1,2):
            for i,(a,f) in enumerate(kinds):
                for t in range(100):
                    rows.append(dict(seed=seed,nid=i,t=t,attack=a,fault=f,
                         episode=i if a!="normal" else -1,fault_episode=i if f!="none" else -1))
        d=pd.DataFrame(rows)
        s={}
        for j,h in enumerate(HEADS):
            y=(d.attack.eq(h) if h in ATTACKS else d.fault.eq(h) if h in CAUSES else d.attack.ne("normal")|d.fault.ne("none")).to_numpy()
            s[h]=np.where(y,.9-.025*j,.01+.015*j)
        cuts,info=choose(d,s,{h:1.1 for h in HEADS})
        p={h:s[h]>cuts[h] for h in HEADS}
        self.assertTrue(all(p[h].any() for h in HEADS if h!="any"))
        self.assertTrue(all(v["false_alerts"]<=v["limit"] for v in report_constraints(d,p).values()))
        self.assertLessEqual(max(cuts.values()),1.)
        self.assertEqual(cuts,choose(d,s,{h:1.1 for h in HEADS})[0])
