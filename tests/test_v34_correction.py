import unittest,re
from pathlib import Path
import numpy as np
from ss7lab import v34_correction as V
class CorrectionTests(unittest.TestCase):
    def test_budget(self):
        for stage in V.STAGES:
            self.assertEqual(stage+2*V.EXTRA[stage],450)
            self.assertEqual(V.tree_total(stage,1,np.array([[True,False]])),stage+V.EXTRA[stage])
    def test_both_and_protection(self):
        s=np.array([.95,.95,.4,.4,.1]);p=np.array([False,True,False,False,False]);prot=np.array([False,True,False,False,False]);ev=np.array([False,False,False,False,True])
        u=np.array([.1,.1,.9,.1,.9]);v=np.array([.9,.9,.1,.1,.1])
        par=dict(base_cut=.9,lo=.2,hi=1.,evidence=True,rescue_cut=.5,veto_cut=.5)
        a,g=V.offline(s,u,v,p,prot,ev,par)
        np.testing.assert_array_equal(a,[False,True,True,False,True])
        self.assertFalse((g[:,0]&g[:,1]).any())
        a,_=V.offline(s,u,v,p,prot,ev,par,"base")
        np.testing.assert_array_equal(a,[True,True,False,False,False])
    def test_veto_cut(self):
        v=np.array([.1,.5,.5,.9])
        self.assertGreaterEqual(int((v>V.veto_cut(v,2)).sum()),2)
        self.assertIsNone(V.veto_cut(v,5))
    def test_cli_forwarding(self):
        from unittest.mock import patch
        args=["v34","--mode","evaluate","--seed","122201","--condition","control"]
        for k in ("input","hierarchy","model","calibration","reference","reference-calibration","previous-calibration","v28-calibration","flatref","out"):args.extend(["--"+k,k])
        with patch("sys.argv",args),patch.object(V,"evaluate") as call:
            V.main()
            call.assert_called_once_with(Path("input"),122201,"control",Path("hierarchy"),Path("model"),Path("calibration"),Path("reference"),Path("reference-calibration"),Path("previous-calibration"),Path("v28-calibration"),Path("flatref"),Path("out"))
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v34-correction.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|test), seed: (\d+), condition: (control|combined)\}",f.read_text())]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
