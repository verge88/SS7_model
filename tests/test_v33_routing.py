import unittest,re
from pathlib import Path
import numpy as np
from ss7lab import v33_routing as V
class RoutingTests(unittest.TestCase):
    def test_budget(self):
        for stage in V.STAGES:self.assertEqual(V.tree_total(stage,1,1,np.ones((1,2),bool)),450)
    def test_protection_and_routing(self):
        s=np.array([.95,.4,.4,.1]);p=np.array([False,False,False,True]);ev=np.array([False,False,True,False])
        r={"attack":np.array([.9,.9,.1,.9]),"fault":np.array([.9,.1,.1,.9])}
        z={"attack":np.array([.1,.9,.1,.1]),"fault":np.array([.1,.1,.9,.1])}
        par=dict(base_cut=.9,route={"attack":.5,"fault":.5},cut={"attack":.5,"fault":.5},evidence=True)
        a,g=V.offline(s,r,z,p,ev,par)
        np.testing.assert_array_equal(a,[True,True,True,True])
        np.testing.assert_array_equal(g,[[False,False],[True,False],[False,True],[False,False]])
    def test_cli_forwarding(self):
        from unittest.mock import patch
        args=["v33","--mode","evaluate","--seed","121201","--condition","control"]
        for k in ("input","hierarchy","model","calibration","reference","reference-calibration","previous-calibration","v28-calibration","flatref","out"):args.extend(["--"+k,k])
        with patch("sys.argv",args),patch.object(V,"evaluate") as call:
            V.main()
            call.assert_called_once_with(Path("input"),121201,"control",Path("hierarchy"),Path("model"),Path("calibration"),Path("reference"),Path("reference-calibration"),Path("previous-calibration"),Path("v28-calibration"),Path("flatref"),Path("out"))
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v33-routing.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|test), seed: (\d+), condition: (control|combined)\}",f.read_text())]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
