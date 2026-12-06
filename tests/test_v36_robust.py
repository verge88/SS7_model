import unittest,re
from pathlib import Path
import numpy as np
from ss7lab import v36_robust as V
class RobustTests(unittest.TestCase):
    def test_strata(self):
        s=np.array([.1,.2,.3,.4,.5,.6]);n=np.ones(6,bool);p=np.zeros(6,bool)
        g=[("a",np.array([0,1,2]),1),("b",np.array([3,4,5]),1)]
        cut=V.robust_flat_cut(s,n,p,3,g)["global"]
        a=s>cut
        self.assertLessEqual(int(a.sum()),3)
        self.assertTrue(all(int(a[ix].sum())<=k for _,ix,k in g))
    def test_rescue_tightening(self):
        s=np.array([.9,.4,.3,.2]);u=np.array([.1,.9,.8,.7]);v=np.zeros(4);n=np.ones(4,bool);p=np.zeros(4,bool)
        par=dict(base_cut=.8,lo=.1,hi=1.,evidence=False,rescue_cut=.5,veto_cut=1.)
        a,g=V.V34.offline(s,u,v,p,p,p,par)
        groups=[("a",np.array([0,1]),1),("b",np.array([2,3]),1)]
        q,aa,gg=V.tighten_rescue(a,g,u,v,n,p,p,p,s,par,groups)
        self.assertTrue(np.all(~aa|a))
        self.assertTrue(all(int(aa[ix].sum())<=k for _,ix,k in groups))
        self.assertIsNone(V.tighten_rescue(a,g,u,v,n,p,p,p,s,par,[("a",np.array([0]),0)]))
    def test_cli_forwarding(self):
        from unittest.mock import patch
        args=["v36","--mode","evaluate","--seed","124201","--condition","control"]
        for k in ("input","hierarchy","model","calibration","reference","reference-calibration","previous-calibration","v28-calibration","flatref","out"):args.extend(["--"+k,k])
        with patch("sys.argv",args),patch.object(V,"evaluate") as call:
            V.main()
            call.assert_called_once_with(Path("input"),124201,"control",Path("hierarchy"),Path("model"),Path("calibration"),Path("reference"),Path("reference-calibration"),Path("previous-calibration"),Path("v28-calibration"),Path("flatref"),Path("out"))
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v36-robust.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|test), seed: (\d+), condition: (control|combined)\}",f.read_text())]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
