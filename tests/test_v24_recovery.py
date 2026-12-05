import re
import unittest
from pathlib import Path
import pandas as pd
from ss7lab import v24_refinement as V
from ss7lab.v24_error_analysis import analyze

class V24RecoveryTests(unittest.TestCase):
    def test_matrix(self):
        path=Path(__file__).resolve().parents[1]/".github/workflows/v24-refinement.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (train|cal|test), seed: (\d+), condition: (control|combined)\}",path.read_text())]
        expected=[(V.split(s),s,c) for s,c in V.specs(V.TRAIN)+V.specs(V.CAL)]
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
    def test_error_decomposition(self):
        d=pd.DataFrame(dict(attack=["normal","normal","compromise","normal"],fault=["none","none","none","memory_leak"],
            role=["SP"]*4,baseline_decision=[2,0,0,1],candidate_decision=[0,2,2,0]))
        r={(x["family"],x["kind"]):x for x in analyze(d)}
        for k in ("normal",):
            self.assertEqual(r["joint",k]["recovered"],1)
            self.assertEqual(r["joint",k]["regressed"],1)
        self.assertEqual(r["attack","compromise"]["recovered"],1)
        self.assertEqual(r["fault","memory_leak"]["regressed"],1)
