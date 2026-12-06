import unittest,re
from pathlib import Path
import numpy as np
import pandas as pd
from ss7lab import v39_attribution as V
class AttributionTests(unittest.TestCase):
    def test_exact_budget(self):
        base=np.array([True,False,False,False,False])
        l=dict(attack=np.array([.9,.8,.7,.1,.2]),fault=np.array([.1,.2,.3,.9,.8]))
        g=[("pool",np.arange(5),3),("last",np.array([3,4]),1)]
        for share in V.RESCUE_SHARES:
            a,f=V.rescue_cuts(base,l,g,share)
            al=V.union_alarm(base,np.zeros(5,bool),np.zeros(5,bool),l,dict(preserve=False,attack_rescue=a,fault_rescue=f))
            self.assertTrue(np.all(~base|al))
            self.assertTrue(all(int(al[ix].sum())<=k for _,ix,k in g))
        self.assertIsNone(V.rescue_cuts(base,l,[("zero",np.arange(5),0)],.5))
    def test_type_gate_and_preserve(self):
        d=pd.DataFrame(index=range(3))
        ah={h:np.zeros(3,bool) for h in V.ATTACKS};ah[V.ATTACKS[0]][0]=True
        raw=V.any_head(ah,3);base=np.array([False,True,False])
        per={h:np.ones(3) for h in V.ATTACKS}
        l=dict(attack=np.zeros(3),fault=np.ones(3),per=per,best=np.array([1,1,1]))
        par=dict(preserve=True,attack_rescue=1.,fault_rescue=1.,class_cuts={h:.5 for h in V.ATTACKS},fault_cut=.5)
        al=V.union_alarm(base,raw,np.zeros(3,bool),l,par)
        np.testing.assert_array_equal(al,[True,True,False])
        h,f,t=V.classify(d,al,ah,l,{"link_failure":np.ones(3,bool)},par)
        self.assertTrue(h[V.ATTACKS[0]][0])
        self.assertFalse(h[V.ATTACKS[1]][0])
        self.assertTrue(h[V.ATTACKS[1]][1])
        np.testing.assert_array_equal(f,al)
        np.testing.assert_array_equal(t["link_failure"],al)
        self.assertFalse(V.any_head(h,3)[2])
    def test_weights(self):
        w=V.class_weights(np.array([1,1,1,2,2,2]),np.array([0,0,1,0,1,1]))
        self.assertAlmostEqual(w.sum(),6)
        self.assertAlmostEqual(w[:2].sum(),w[2])
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v39-attribution.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|cert|test), seed: (\d+), condition: (control|combined)\}",f.read_text().split("  fit:")[0])]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("cert",s,c) for s,c in V.specs(V.CERT))
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
