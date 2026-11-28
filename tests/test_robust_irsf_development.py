import unittest
import numpy as np
from ss7lab import robust_irsf_development as U
from ss7lab import irsf_development as Q

class RobustIRSFTest(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(len(U.CAL),16)
        self.assertEqual(len(U.TEST),8)
        self.assertFalse(set(U.CAL+U.TEST)&set(Q.TEST))
        self.assertFalse(set(U.TRAIN)&set(U.CAL+U.TEST))
        self.assertLess(U.RAW_CAL,Q.RAW_CAL)
        self.assertLess(U.NOTICE_CAL,Q.NOTICE_CAL)
    def test_ensemble_only_changes_irsf(self):
        p={"frozen:"+h:np.array([.2,.0]) for h in Q.HEADS}
        p["irsf29:proc_behavior"]=np.array([.8,.0])
        for a,x in zip(Q.ARMS,[.3,.6,.9]):
            p["irsf29:"+a]=np.array([x,.0])
        v=U.variants(p)
        np.testing.assert_allclose(v["ensemble"][Q.IRSF],[.6,0.])
        for h in Q.HEADS:
            if h!=Q.IRSF:np.testing.assert_array_equal(v["ensemble"][h],v["proc"][h])
if __name__=="__main__":unittest.main()
