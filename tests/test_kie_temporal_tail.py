import unittest
import importlib.util
@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"torch optional outside benchmark")
class TemporalTailTests(unittest.TestCase):
    def test_seed_protocol(self):
        from ss7lab import kie_temporal_tail as T
        seen=[]
        for run in T.RUNS:
            a=[T.seed_for(run,p) for p in T.CAL];b={T.seed_for(run,p) for p in T.TEST}
            self.assertEqual(len(b),1);self.assertEqual(len(set(a)|b),5)
            seen.extend(a+list(b))
        self.assertEqual(len(set(seen)),25)
        self.assertTrue(all(s>89005 for s in seen))
    def test_causality_and_resets(self):
        import numpy as np
        import pandas as pd
        from ss7lab import kie_temporal_tail as T
        d=pd.DataFrame(dict(nid=[1]*60+[2]*40,t=list(range(60))+list(range(40)),kie_received=1,kie_age=0))
        v=np.linspace(.05,.95,len(d));d.loc[32,"kie_received"]=0
        a=T.windows(d,v);v2=v.copy();v2[45:]=.99;b=T.windows(d,v2)
        for n in T.WINDOWS:
            np.testing.assert_allclose(a[n][:45],b[n][:45],equal_nan=True)
            self.assertTrue(np.isnan(a[n][32]))
        self.assertAlmostEqual(a[10][9],v[:10].mean())
        self.assertTrue(np.isnan(a[10][41]));self.assertTrue(np.isfinite(a[10][42]))
        self.assertTrue(np.isnan(a[30][60]));self.assertTrue(np.isfinite(a[30][89]))
    def test_rank(self):
        import numpy as np
        from ss7lab import kie_temporal_tail as T
        p=T.rank(np.array([0.,.1,.2,.3,.9,1.,np.nan]),np.array([.1,.2,.2,.3]))
        self.assertTrue(np.all(np.diff(p[:-1])>=0))
        self.assertEqual(p[-1],0.)
        self.assertTrue(np.all((p>=0)&(p<1)))
if __name__=="__main__":unittest.main()
