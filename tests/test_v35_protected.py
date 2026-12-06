import unittest,re
from pathlib import Path
import numpy as np
import pandas as pd
from ss7lab import v35_protected as V
class ProtectedTests(unittest.TestCase):
    def test_temporal(self):
        v=np.array([.9,.8,.7,.6,.5]);g=np.array([True,True,True,False,True]);adj=np.array([False,True,False,True,True])
        q,m=V.effective(v,g,adj,2)
        np.testing.assert_array_equal(m,[False,True,False,False,False])
        self.assertAlmostEqual(q[1],.8)
    def test_protection(self):
        from unittest.mock import patch
        d=pd.DataFrame(dict(seed=[1,1,1,1,2],nid=[1,1,1,1,1],t=[1,2,4,5,6]))
        with patch.object(V.V34,"protected",return_value=np.array([True,False,False,True,False])):
            adj,p=V.context(d)
        np.testing.assert_array_equal(adj,[False,True,False,True,False])
        np.testing.assert_array_equal(p[2],[True,True,False,True,False])
    def test_offline(self):
        s=np.array([.95,.95,.95,.4]);u=np.array([.1,.1,.1,.9]);v=np.array([.9,.9,.9,.1]);p=np.zeros(4,bool)
        ctx=(np.array([False,True,True,True]),{1:p,2:np.array([False,False,True,False])})
        par=dict(base_cut=.9,lo=.2,hi=1.,evidence=False,rescue_cut=.5,veto_cut=.5,history=2,window=2)
        a,g=V.offline(s,u,v,p,ctx,p,par)
        np.testing.assert_array_equal(a,[True,False,True,True])
        self.assertFalse((g[:,0]&g[:,1]).any())
    def test_cli_forwarding(self):
        from unittest.mock import patch
        args=["v35","--mode","evaluate","--seed","123201","--condition","control"]
        for k in ("input","hierarchy","model","calibration","reference","reference-calibration","previous-calibration","v28-calibration","flatref","out"):args.extend(["--"+k,k])
        with patch("sys.argv",args),patch.object(V,"evaluate") as call:
            V.main()
            call.assert_called_once_with(Path("input"),123201,"control",Path("hierarchy"),Path("model"),Path("calibration"),Path("reference"),Path("reference-calibration"),Path("previous-calibration"),Path("v28-calibration"),Path("flatref"),Path("out"))
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v35-protected.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|test), seed: (\d+), condition: (control|combined)\}",f.read_text())]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
