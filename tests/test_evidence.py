import unittest,ast,inspect
from collections import Counter
import numpy as np
import pandas as pd
from ss7lab import evidence_development as Q

class EvidenceTest(unittest.TestCase):
    def test_ties_and_cap(self):
        ref=np.array([0.,1.,1.,2.])
        a=Q.evidence(np.array([0.,1.,1.,2.,3.,100.]),ref)
        self.assertEqual(a[1],a[2]);self.assertEqual(a[-1],a[-2])
        self.assertTrue((np.diff(a)>=0).all())
        self.assertLessEqual(a.max(),Q.MAX_EVIDENCE)
    def test_causal_gaps(self):
        d=pd.DataFrame(dict(nid=np.repeat([1,2],80),t=np.tile(np.arange(80),2)))
        z=np.ones(160);z[10]=np.nan
        for kind in ("mean","scan"):
            a=Q.sequential(d,z,kind);x=z.copy();x[40:80]=4
            b=Q.sequential(d,x,kind);np.testing.assert_equal(a[:40],b[:40])
            self.assertTrue((a[10:15]==-1e6).all())
            self.assertTrue((a[80:84]==-1e6).all())
            self.assertGreater(a[15],0)
        self.assertGreater(Q.sequential(d,z,"scan")[60],Q.sequential(d,z,"mean")[60])
    def test_entrypoints(self):
        tree=ast.parse(inspect.getsource(Q));c=Counter(n.name for n in tree.body if isinstance(n,ast.FunctionDef))
        self.assertTrue(all(v==1 for v in c.values()))
        self.assertEqual(list(inspect.signature(Q.run_cal).parameters),["root","prior","prior11","prior14","out"])
        self.assertEqual(len(set(Q.REF+Q.CAL+Q.TEST)),20)
if __name__=="__main__":unittest.main()
