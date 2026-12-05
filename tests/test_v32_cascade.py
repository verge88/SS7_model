import unittest,re
from pathlib import Path
import numpy as np
from ss7lab import v32_cascade as V
class CascadeTests(unittest.TestCase):
    def test_budget(self):
        for k,v in V.ALLOC.items():self.assertEqual(sum(v),450)
        self.assertAlmostEqual(V.mean_trees(90,.25),180.)
    def test_gate(self):
        s=np.array([.1,.5,.9,.95]);u=np.array([.99,.99,.1,.1]);p=np.array([False,False,False,True])
        q=dict(lo=.2,hi=.8,cut=.8)
        a,g=V.offline_alarm(s,u,p,q)
        np.testing.assert_array_equal(g,[False,True,False,False])
        np.testing.assert_array_equal(a,[False,True,True,True])
    def test_gate_cut(self):
        s=np.array([.1,.4,.6,.9]);u=np.array([.9,.8,.7,.1]);n=np.ones(4,bool);p=np.zeros(4,bool)
        cut=V.gate_cut(s,u,n,p,.2,.8,2)
        a,_=V.offline_alarm(s,u,p,dict(lo=.2,hi=.8,cut=cut))
        self.assertEqual(int(a.sum()),2)
        self.assertIsNone(V.gate_cut(s,u,n,p,.2,.8,0))
    def test_cli_forwarding(self):
        from unittest.mock import patch
        args=["v32","--mode","evaluate","--seed","120201","--condition","control"]
        for k in ("input","hierarchy","model","calibration","reference","reference-calibration","previous-calibration","v28-calibration","flatref","out"):args.extend(["--"+k,k])
        with patch("sys.argv",args),patch.object(V,"evaluate") as call:
            V.main()
            call.assert_called_once_with(Path("input"),120201,"control",Path("hierarchy"),Path("model"),Path("calibration"),Path("reference"),Path("reference-calibration"),Path("previous-calibration"),Path("v28-calibration"),Path("flatref"),Path("out"))
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v32-cascade.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|test), seed: (\d+), condition: (control|combined)\}",f.read_text())]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
