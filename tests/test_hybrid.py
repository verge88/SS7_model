import unittest
import numpy as np
import pandas as pd
from ss7lab.hybrid_development import smooth,ALLOCATIONS,HEADS,CAL,TEST,CANDIDATES
from ss7lab import temporal_development as T
from ss7lab import detectors as D

class HybridTest(unittest.TestCase):
    def test_smooth_no_future(self):
        d=pd.DataFrame({"nid":[1,1,1,2,2,2,2],"t":[0,1,2,0,1,9,10]})
        p=np.array([.1,.2,.3,.6,.7,.8,.9]);a=smooth(d,p,7)
        q=p.copy();q[2:]=.99;b=smooth(d,q,7)
        np.testing.assert_allclose(a[:2],b[:2])
        self.assertAlmostEqual(a[3],p[3])
        self.assertAlmostEqual(a[5],p[5])
        np.testing.assert_allclose(smooth(d,p,1),p)
    def test_splits_and_weights(self):
        self.assertFalse(set(CAL+TEST)&set(D.TRAIN+D.CAL+D.TEST+T.TEST))
        self.assertFalse(set(CAL)&set(TEST))
        for w in ALLOCATIONS:
            self.assertEqual(len(w),len(HEADS))
            self.assertAlmostEqual(sum(w),1)
            self.assertTrue(all(x>0 for x in w))
if __name__=="__main__":unittest.main()
