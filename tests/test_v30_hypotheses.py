import unittest,re
from pathlib import Path
import numpy as np
from ss7lab import v30_hypotheses as V
class HypothesesTests(unittest.TestCase):
    def test_joint_labels(self):
        y={"attack":np.array([False,True,False,True]),"fault":np.array([False,False,True,True])}
        np.testing.assert_array_equal(V.joint_target(y),[0,1,2,3])
    def test_skip(self):
        x=np.zeros((4,240),np.float32);q=np.array([[.2,.3]]*4)
        self.assertEqual(V.upper_inputs(q,x,"scores").shape,(4,2))
        self.assertEqual(V.upper_inputs(q,x,"skip").shape,(4,242))
        np.testing.assert_array_equal(V.upper_inputs(q,x,"skip")[:,:2],V.upper_inputs(q,x,"scores"))
    def test_factorial(self):
        p=V.contrasts()
        for h in ("H1_skip","H2_joint","H3_nonlinear","H4_capacity"):
            self.assertEqual(sum(z[0]==h and not z[1].endswith("_max") for z in p),8)
    def test_evaluate_cli_forwarding(self):
        from unittest.mock import patch
        args=["v30","--mode","evaluate","--seed","118201","--condition","control"]
        for k in ("input","hierarchy","model","calibration","reference","reference-calibration","previous-calibration","v28-calibration","flatref","out"):
            args.extend(["--"+k,k])
        with patch("sys.argv",args),patch.object(V,"evaluate") as call:
            V.main()
            call.assert_called_once_with(Path("input"),118201,"control",Path("hierarchy"),Path("model"),Path("calibration"),Path("reference"),Path("reference-calibration"),Path("previous-calibration"),Path("v28-calibration"),Path("flatref"),Path("out"))
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v30-hypotheses.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|test), seed: (\d+), condition: (control|combined)\}",f.read_text())]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
