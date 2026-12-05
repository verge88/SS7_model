import unittest
import numpy as np
import pandas as pd
from ss7lab.temporal_fusion import TRAIN,CAL,TEST,features,alert,decide,assess,supported,profile,lifetime,condition_for
from ss7lab.hybrid_incidents import HEADS
from ss7lab.incident_diagnosis import ATTACKS
from ss7lab.fault_diagnosis_health import any_label

class TemporalFusionTests(unittest.TestCase):
    def frame(self):
        d=pd.DataFrame(dict(seed=1,nid=1,t=range(16),role="SP",attack="normal",episode=-1,
            fault="none",fault_episode=-1,kie_received=1.,kie_age=0.,
            reported_proc_messages=1.,reported_proc_busy_ms=1.,reported_proc_queue_ms=1.))
        for i in range(38):d["health_dummy"+str(i)]=1.
        for i in range(8):d["life_dummy"+str(i)]=1.
        return d
    def test_causal(self):
        d=self.frame();s={h:np.linspace(0,1,len(d)) for h in HEADS}
        e=np.linspace(0,1,len(d));r=e>.5
        a=pd.DataFrame(dict(observed=3,mismatch=0,authorized_disabled=0),index=d.index)
        f=features(d,s,e,r,a,np.ones(len(d)))
        for n in (1,3,7,12):
            q=features(d.iloc[:n],{k:v[:n] for k,v in s.items()},e[:n],r[:n],a.iloc[:n],np.ones(n))
            pd.testing.assert_frame_equal(f.iloc[:n],q)
        d["attack"]="compromise";d["fault"]="memory_leak"
        pd.testing.assert_frame_equal(f,features(d,s,e,r,a,np.ones(len(d))))
    def test_decision(self):
        d=self.frame()
        for h in HEADS:d["baseline_"+h]=False
        d["baseline_compromise"]=True;d["baseline_decision"]=2;d["baseline_physical"]=True
        d["report_warning"]=False;d.loc[1,"report_warning"]=True
        d["policy_warning"]=False;d.loc[2,"policy_warning"]=True
        score=np.zeros(len(d));score[3]=.9
        q,z,ex=decide(d,score,dict(cut=.5,keep_report=False))
        self.assertEqual(np.flatnonzero(z).tolist(),[2,3])
        self.assertEqual(int(q["compromise"].sum()),2)
        self.assertTrue(d.baseline_compromise.all())
        q,z,ex=decide(d,score,dict(cut=.5,keep_report=True))
        self.assertEqual(np.flatnonzero(z).tolist(),[1,2,3])
    def test_strata(self):
        for seeds in (TRAIN,CAL,TEST):
            self.assertEqual(len({(profile(s),lifetime(s)) for s in seeds}),6)
        for seeds in (TRAIN,CAL):
            self.assertEqual(len({(profile(s),lifetime(s),condition_for(s)) for s in seeds}),12)
    def test_support(self):
        d=self.frame();d.loc[3:7,["attack","episode"]]=["compromise",1]
        a=np.zeros(len(d),bool);a[3:8]=True
        z=assess(d,a,any_label(d),supported(d))
        self.assertEqual(z["raw"]["tp"],5)
        self.assertEqual(z["unsupported"],0)
