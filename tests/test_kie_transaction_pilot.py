import unittest
import importlib.util
import numpy as np
import pandas as pd
@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"torch optional outside benchmark")
class KieTransactionTests(unittest.TestCase):
    def test_seed_pairing(self):
        from ss7lab import kie_transaction_pilot as K
        seen=[]
        for r in K.RUNS:
            a={K.seed_for(r,p) for p in K.TRAIN+K.CAL}
            b={K.seed_for(r,p) for p in K.TEST+K.BASE}
            self.assertEqual(len(a),8)
            self.assertEqual(len(b),1)
            self.assertFalse(a&b)
            seen.extend(list(a|b))
            for p in K.TEST:
                self.assertEqual(K.params(r,p),K.params(r,"base_"+p[5:]))
            for ps in (K.TRAIN,K.CAL):
                self.assertEqual(len({K.params(r,p)[0] for p in ps}),4)
        self.assertEqual(len(set(seen)),45)
    def test_stage_causality(self):
        from ss7lab import kie_transaction_pilot as K
        n=200
        d=pd.DataFrame(dict(nid=np.repeat([1,2],n),t=np.tile(np.arange(n),2),role="SP",kie_received=1,kie_age=0))
        rng=np.random.default_rng(42)
        for direction in ("in","out"):
            for op in K.OPS:
                for j in range(K.stage_count(op)):
                    d["stage_reported_"+direction+"_"+op+"_"+str(j)]=np.log1p(rng.poisson(12,len(d)))
        x=K.stage_features(d)
        q=d.copy()
        q.loc[q.t>=180,[k for k in q if k.startswith("stage_reported_")]]=2.
        y=K.stage_features(q)
        pd.testing.assert_frame_equal(x.loc[d.t<180],y.loc[d.t<180])
        self.assertEqual(len(x.columns),108)
        q.loc[170,"kie_received"]=0
        self.assertTrue(K.stage_features(q).iloc[170].isna().all())
    def test_column_groups(self):
        from ss7lab import kie_transaction_pilot as K
        c=["role_SP","reported_log_in","peer_voice","txn_stage_count"]
        self.assertEqual(K.choose_columns(c,3,"network"),[0,1,2])
        self.assertEqual(K.choose_columns(c,3,"extended"),[0,1,2,3])
        self.assertEqual(K.choose_columns(c,3,"stage"),[0,3])
if __name__=="__main__":unittest.main()
