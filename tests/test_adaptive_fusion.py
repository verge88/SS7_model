import unittest
import importlib.util
import numpy as np
import pandas as pd
@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"torch optional outside benchmark")
class AdaptiveTests(unittest.TestCase):
    def test_seed_protocol(self):
        from ss7lab import adaptive_fusion as A
        seen=[]
        for r in A.E.RUNS:
            tr={A.seed_for(r,p) for p in A.R.TRAIN+A.R.CAL}
            te={A.seed_for(r,p) for p in A.TEST}
            self.assertEqual(len(tr),16)
            self.assertEqual(len(te),1)
            self.assertFalse(tr&te)
            seen.extend(list(te))
            self.assertEqual(A.params(r,"test_zero_background"),("zero_background",0.,True))
        self.assertEqual(len(set(seen)),10)
        self.assertEqual(len(A.NAMES),5)
    def test_causality_and_missing(self):
        from ss7lab import adaptive_fusion as A
        n=200
        d=pd.DataFrame(dict(nid=np.repeat([1,2,3],n),t=np.tile(np.arange(n),3),role="SP",kie_received=1,kie_age=0,
            reported_proc_messages=np.log1p(100.),reported_proc_busy_ms=np.log1p(20.),reported_proc_queue_ms=np.log1p(2.)))
        x=A.adaptive(d)
        q=d.copy();q.loc[q.t>=180,"reported_proc_busy_ms"]=np.log1p(1000.)
        y=A.adaptive(q)
        pd.testing.assert_frame_equal(x.loc[d.t<180],y.loc[d.t<180])
        self.assertEqual(len(x.columns),16)
        q.loc[170,"kie_received"]=0
        self.assertTrue(A.adaptive(q).iloc[170].isna().all())
if __name__=="__main__":unittest.main()
