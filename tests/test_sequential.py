import unittest
import numpy as np
import pandas as pd
from ss7lab.network import OPS
from ss7lab.sequential_development import sequence_features,TRAIN,CAL,TEST

class SequentialTest(unittest.TestCase):
    def frame(self):
        n=220;d=pd.DataFrame(dict(nid=np.repeat([1,2,3],n),t=np.tile(np.arange(n),3),role="SP",
            kie_received=1,kie_age=0,episode=-1,attack="normal",mode="",seed=1))
        for p in ("local_","reported_"):
            for direction in ("in","out"):
                for op in OPS:d[p+direction+"_"+op]=np.log1p(2+d.t%5)
        return d
    def test_causality(self):
        d=self.frame();a=sequence_features(d,"hierarchy");q=d.copy()
        q.loc[q.t>180,"reported_in_sms"]=10.;q["episode"]=5;q["mode"]="truthful"
        b=sequence_features(q,"hierarchy")
        pd.testing.assert_frame_equal(a.loc[d.t<=180],b.loc[d.t<=180])
        self.assertTrue(np.isnan(a.loc[220,"seq_own_in_sms_volume_6"]))
    def test_local_and_stale(self):
        d=self.frame();d.loc[150,"kie_received"]=0
        a=sequence_features(d,"hierarchy");self.assertEqual(a.loc[150,"seq_scan"],0.)
        b=sequence_features(d,"local");self.assertFalse(any("relative" in c for c in b))
        self.assertEqual(len(set(TRAIN+CAL+TEST)),20)
if __name__=="__main__":unittest.main()
