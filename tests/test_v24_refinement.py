import unittest
import numpy as np
import pandas as pd
from ss7lab import v24_refinement as V
from ss7lab import temporal_fusion as R

class RefinementTests(unittest.TestCase):
    def test_split(self):
        self.assertFalse(set(V.TRAIN+V.CAL+V.TEST)&set(R.TRAIN+R.CAL+R.TEST))
        self.assertEqual(len(set(V.TRAIN+V.CAL+V.TEST)),36)
    def test_causal(self):
        d=pd.DataFrame({"seed":1,"nid":[1]*12+[2]*12,"t":list(range(12))*2})
        f=pd.DataFrame({"score_"+h:np.arange(24,dtype=np.float32) for h in (*V.V8.HEADS,"exposure","report")})
        x=V.augment(d,f)
        for n in (1,5,12,13,20):
            pd.testing.assert_frame_equal(x.iloc[:n],V.augment(d.iloc[:n],f.iloc[:n]))
        self.assertTrue(np.isnan(x.iloc[12]["score_exposure_delta1"]))
        self.assertTrue(np.isnan(x.iloc[12]["score_exposure_max3"]))
    def test_reference_threshold(self):
        d=pd.DataFrame({"policy_warning":[False,True,False],"report_warning":[True,False,False]})
        score=np.array([.1,.1,.99])
        np.testing.assert_array_equal(V.alert(d,score,{"cut":.9678545648246454,"keep_report":False}),[False,True,True])
