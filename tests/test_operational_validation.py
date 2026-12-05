import unittest
import numpy as np
import pandas as pd
from ss7lab.operational_validation import confirm,notify,summarize,episode_rows
from ss7lab.hybrid_incidents import HEADS,META

class OperationalTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame(dict(seed=[1]*6+[2]*30,nid=1,t=list(range(4))+[6,7]+list(range(30))))
    def test_confirm(self):
        d=self.frame();a=confirm(d,np.ones(len(d),bool))
        self.assertEqual(np.flatnonzero(a[:6]).tolist(),[2,3])
        self.assertFalse(a[6:8].any())
        for n in range(1,len(d)+1):
            np.testing.assert_array_equal(a[:n],confirm(d.iloc[:n],np.ones(n,bool)))
    def test_cooldown(self):
        d=self.frame();a=confirm(d,np.ones(len(d),bool));z=notify(d,a)
        self.assertEqual(np.flatnonzero(z).tolist(),[2,8,28])
        for n in range(1,len(d)+1):
            np.testing.assert_array_equal(z[:n],notify(d.iloc[:n],a[:n]))
    def test_mixed_and_boundary(self):
        d=pd.DataFrame(dict(seed=1,nid=1,t=range(30),role="SP",attack="normal",episode=-1,
            fault="none",fault_episode=-1))
        d.loc[1:12,["attack","episode"]]=["compromise",1]
        d.loc[2:8,["fault","fault_episode"]]=["report_freeze",2]
        d["report_warning"]=False;d.loc[2:8,"report_warning"]=True
        d["policy_warning"]=False;d["joint_physical"]=False
        d["joint_decision"]=np.where(d.attack.ne("normal"),2,0)
        for h in HEADS:d["joint_"+h]=False
        d["joint_compromise"]=d.attack.ne("normal")
        d["joint_any"]=d.report_warning
        z,events,ep=summarize(d,"joint","any_union")
        self.assertEqual(z["notifications"],1)
        self.assertEqual(events.t.tolist(),[3])
        self.assertEqual(z["unsupported_notifications"],0)
        self.assertEqual(ep.notified.sum(),1) # fault confirmation begins at t=4, cooldown prevents repeat
        self.assertEqual(ep.typed_notified.sum(),1)
