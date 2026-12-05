import unittest,re
from pathlib import Path
import numpy as np
import pandas as pd
from ss7lab import v31_hierarchy as V
class BudgetedTests(unittest.TestCase):
    def test_budget(self):
        for k,v in V.ALLOC.items():self.assertEqual(sum(v),k)
    def test_weights(self):
        y=np.array([False,False,True,True]*2);s=np.repeat([1,2],4)
        w=V.hard_weights(s,y,np.array([.1,.9,.1,.9]*2))
        self.assertAlmostEqual(w[y].sum(),4.)
        self.assertAlmostEqual(w[~y].sum(),4.)
        self.assertGreater(w[1],w[0]);self.assertGreater(w[2],w[3])
    def test_thresholds(self):
        d=pd.DataFrame(dict(role=["SP","SP","STP","STP"],policy_warning=[False]*4))
        s=np.array([.1,.9,.3,.8]);n=np.ones(4,bool);policy=np.zeros(4,bool)
        for mode in V.MODES:
            cut=V.thresholds(d,s,n,policy,2,mode)
            self.assertLessEqual(int(V.alarm(d,s,cut).sum()),2)
    def test_cli_forwarding(self):
        from unittest.mock import patch
        args=["v31","--mode","evaluate","--seed","119201","--condition","control"]
        for k in ("input","hierarchy","model","calibration","reference","reference-calibration","previous-calibration","v28-calibration","flatref","out"):args.extend(["--"+k,k])
        with patch("sys.argv",args),patch.object(V,"evaluate") as call:
            V.main()
            call.assert_called_once_with(Path("input"),119201,"control",Path("hierarchy"),Path("model"),Path("calibration"),Path("reference"),Path("reference-calibration"),Path("previous-calibration"),Path("v28-calibration"),Path("flatref"),Path("out"))
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v31-hierarchy.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|test), seed: (\d+), condition: (control|combined)\}",f.read_text())]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
