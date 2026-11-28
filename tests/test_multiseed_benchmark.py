import unittest
import importlib.util
import numpy as np
import pandas as pd

@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"torch optional outside benchmark")
class MultiseedTests(unittest.TestCase):
    def test_protocol(self):
        from ss7lab import multiseed_benchmark as B
        seeds=[B.seed_for(r,p) for r in B.RUNS for p in B.PHASES]
        self.assertEqual(len(seeds),50);self.assertEqual(len(set(seeds)),50)
        self.assertEqual(len(B.NAMES),11)
        self.assertEqual(len(B.ALL),16)
        self.assertEqual(B.seed_for(10,"test"),63410)
    def test_sequence_causal(self):
        from ss7lab import multiseed_benchmark as B
        d=pd.DataFrame({"nid":[1,1,1,2,2],"t":[1,2,4,1,2]})
        a=B.lag_indices(d)
        self.assertTrue(np.all(a<=np.arange(len(d))[:,None]))
        np.testing.assert_array_equal(a[2],np.full(B.L,2))
        np.testing.assert_array_equal(a[4,:-1],np.full(B.L-1,3))
    def test_stack_order(self):
        from ss7lab import multiseed_benchmark as B
        p={n:{"all":np.full(3,i)} for i,n in enumerate(B.NAMES[:8])}
        np.testing.assert_array_equal(B.stack_matrix(p),np.tile(np.arange(8),(3,1)))
if __name__=="__main__":unittest.main()
