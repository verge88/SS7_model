import unittest,re
from pathlib import Path
import numpy as np
from ss7lab import v38_independent as V
class IndependentTests(unittest.TestCase):
    def test_cut(self):
        for k in range(5):
            s=np.array([.1,.4,.4,.9])
            self.assertLessEqual(int((s>V.cut(s,k)).sum()),k)
    def test_union_budget(self):
        a={"a":np.array([.9,.7,.2,.1]),"b":np.array([.8,.1,.9,.2])}
        base=np.array([True,False,False,False])
        g=[("pool",np.arange(4),2),("last",np.array([2,3]),1)]
        cuts=V.allocate(a,("a","b"),base,g)
        self.assertIsNotNone(cuts)
        out=base|V.any_head({h:a[h]>v for h,v in cuts.items()},4)
        self.assertTrue(out[0])
        self.assertLessEqual(int(out.sum()),2)
        self.assertIsNone(V.allocate(a,("a",),base,[("pool",np.arange(4),0)]))
    def test_frozen_heads(self):
        import pandas as pd
        d=pd.DataFrame({"baseline_"+h:[True,False] for h in V.ATTACKS})
        d["policy_warning"]=[False,False]
        al,ha,hf,fa=V.decisions(d,{},{"fault":np.array([0.,.9])},{"attack":"frozen","acuts":{},"fcuts":{"fault":.5}})
        np.testing.assert_array_equal(al,[True,True])
        self.assertTrue(all(v[0] and not v[1] for v in ha.values()))
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v38-independent.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|cert|test), seed: (\d+), condition: (control|combined)\}",f.read_text().split("  calibrate:")[0])]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("cert",s,c) for s,c in V.specs(V.CERT))
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
