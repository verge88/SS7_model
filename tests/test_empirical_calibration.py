import unittest
import importlib.util
import numpy as np
@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"torch optional")
class EmpiricalTests(unittest.TestCase):
    def test_reference(self):
        from ss7lab import empirical_calibration as C
        self.assertEqual(len(C.FIT),6)
        self.assertEqual(len(C.CHECK),4)
        self.assertFalse(set(C.FIT)&set(C.CHECK))
        self.assertEqual(C.CDF148[5],.526)
        self.assertTrue(np.all(np.diff(C.CDF315)>=0))
    def test_baseline_clipping(self):
        from ss7lab import empirical_calibration as C
        np.testing.assert_array_equal(C.baseline_cdf(np.array([1.,3.,600.,900.])),[0.,0.,1.,1.])
    def test_seeds(self):
        from ss7lab import empirical_calibration as C
        s={C.seed_for(r,p) for r in C.E.RUNS for p in C.E.PHASES}
        self.assertEqual(len(s),180)
        self.assertFalse(s&set(range(72001,72011)))
    def test_cdf(self):
        from ss7lab import empirical_calibration as C
        p=[.35,1.44,.33,2.01,.55]
        f=C.cdf(p,C.KNOTS)
        self.assertTrue(np.all(np.diff(f)>0))
        self.assertTrue(100<C.mean(p)<250)
if __name__=="__main__":unittest.main()
