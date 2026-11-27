import unittest
import numpy as np
import pandas as pd
from ss7lab.network import OPS
from ss7lab.temporal_development import augment,columns,truth,usable

class TemporalTest(unittest.TestCase):
    def frame(self):
        n=200
        d=pd.DataFrame(dict(nid=np.ones(n,int),t=np.arange(n),kie_received=np.ones(n),kie_age=np.zeros(n),
            attack="normal",mode="",episode=-1,seed=1,role_SP=1.,severity=0.))
        for op in OPS:
            for c in ("in","out","begin","complete","relay","share_out"):
                d["reported_"+c+"_"+op]=np.log1p(np.arange(n)%5+1.)
        d["reported_log_in"]=1.;d["reported_log_out"]=1.;d["reported_imbalance"]=0.;d["reported_drop"]=0.
        return d
    def test_future_and_metadata(self):
        d=self.frame();a=augment(d)
        q=d.copy();q.loc[151:,"reported_in_sms"]=8.;q["attack"]="compromise";q["mode"]="truthful"
        b=augment(q);c=[x for x in a if x.startswith("behavior_")]
        pd.testing.assert_frame_equal(a.loc[:150,c],b.loc[:150,c])
        names=columns(a,"compromise_behavior")
        self.assertNotIn("mode",names);self.assertNotIn("attack",names);self.assertNotIn("episode",names)
    def test_gap_and_stale(self):
        d=self.frame();d.loc[100:,"t"]+=10;d.loc[50:60,"kie_received"]=0
        a=augment(d);self.assertTrue(np.isnan(a.loc[100,"behavior_reported_in_sms_mean3"]))
        self.assertTrue(np.isnan(a.loc[56,"behavior_reported_in_sms_mean3"]))
    def test_training_labels(self):
        d=self.frame();d.loc[0:1,"attack"]="compromise";d.loc[0,"mode"]="truthful";d.loc[1,"mode"]="partial"
        self.assertEqual(truth(d,"compromise_behavior").sum(),1)
        self.assertFalse(usable(d,"compromise_behavior")[1])
if __name__=="__main__":unittest.main()
