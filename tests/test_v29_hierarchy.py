import unittest,re
from pathlib import Path
import numpy as np
from ss7lab import v29_hierarchy as V
class HierarchyTests(unittest.TestCase):
    def test_equal_budget(self):
        s=np.array([.1,.2,.3,.4,.5]);n=np.ones(5,bool);p=np.array([True,False,False,False,False])
        c=V.cut_for(s,n,p,2)
        self.assertEqual(int(((s>c)|p).sum()),2)
    def test_weights(self):
        s=np.array([1,1,1,2,2,2]);y=np.array([False,False,True,False,True,True])
        w=V.weights(s,y)
        self.assertAlmostEqual(w[y].sum(),3.)
        self.assertAlmostEqual(w[~y].sum(),3.)
    def test_fusion_finite(self):
        self.assertTrue(np.isfinite(V.fusion_inputs(np.array([0.,1.]),np.array([1.,0.]))).all())
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v29-hierarchy.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|test), seed: (\d+), condition: (control|combined)\}",f.read_text())]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
