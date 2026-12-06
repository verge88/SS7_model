import unittest,re
from pathlib import Path
import numpy as np
from ss7lab import v37_tail as V
from ss7lab import tail_mining as T
class TailTests(unittest.TestCase):
    def test_pauc(self):
        y=np.array([0,0,1,1],bool)
        self.assertAlmostEqual(T.partial_auc(y,np.array([0.,.1,.8,.9]),.1),1.)
        self.assertAlmostEqual(T.partial_auc(y,np.array([.9,.8,.1,0.]),.1),0.)
    def test_weights(self):
        s=np.array([1]*6);y=np.array([False]*4+[True]*2);z=np.array([.1,.2,.3,.9,.2,.95]);w=np.ones(6)
        a=T.tail_weights(s,y,z,w,{1:1000})
        self.assertGreater(a[3],a[0]);self.assertGreater(a[4],a[5])
        self.assertAlmostEqual(a[~y].sum(),4);self.assertAlmostEqual(a[y].sum(),2)
    def test_folds(self):
        f=T.folds_for(np.array(V.DEV),V.DEV)
        self.assertEqual(len(f),24)
        self.assertEqual(np.bincount(f).tolist(),[8,8,8])
        for i in range(3):
            self.assertEqual(int((f[:12]==i).sum()),4)
            self.assertEqual(int((f[12:]==i).sum()),4)
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v37-tail.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|cert|test), seed: (\d+), condition: (control|combined)\}",f.read_text().split("  fit:")[0])]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("cert",s,c) for s,c in V.specs(V.CERT))
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
