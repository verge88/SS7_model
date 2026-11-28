import unittest
import importlib.util
import numpy as np
import pandas as pd

@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"torch optional outside benchmark")
class ExpandedTests(unittest.TestCase):
    def test_seed_protocol(self):
        from ss7lab import expanded_multiseed as B
        from ss7lab import multiseed_benchmark as P
        seeds=[B.seed_for(r,p) for r in B.RUNS for p in B.PHASES]
        self.assertEqual(len(seeds),180)
        self.assertEqual(len(set(seeds)),180)
        self.assertFalse(set(seeds)&{P.seed_for(r,p) for r in P.RUNS for p in P.PHASES})
        self.assertEqual(B.ALL,P.ALL)
        self.assertEqual(B.seed_for(10,"test"),66710)
        for run in B.RUNS:
            self.assertEqual(set(B.profile_for(run,p) for p in B.TRAIN_PHASES),set(B.PROFILES))
            self.assertEqual(set(B.profile_for(run,p) for p in B.CAL_PHASES),set(B.PROFILES))
    def test_sequence_causal(self):
        from ss7lab import expanded_multiseed as B
        d=pd.DataFrame({"nid":[1,1,1,2,2],"t":[1,2,4,1,2]})
        a=B.lag_indices(d)
        np.testing.assert_array_equal(a[2],np.full(B.L,2))
        np.testing.assert_array_equal(a[4,:-1],np.full(B.L-1,3))
    def test_stack_order(self):
        from ss7lab import expanded_multiseed as B
        p={n:{"all":np.full(3,i)} for i,n in enumerate(B.NAMES[:8])}
        np.testing.assert_array_equal(B.stack_matrix(p),np.tile(np.arange(8),(3,1)))
if __name__=="__main__":unittest.main()
