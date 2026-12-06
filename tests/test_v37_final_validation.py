import unittest,re
from collections import Counter
from pathlib import Path
import numpy as np
from ss7lab import v37_final_validation as V
from ss7lab.report_fault import ReportCache

class FinalValidationTests(unittest.TestCase):
    def test_lag_advances(self):
        c=ReportCache();f=V.delayed_publish("report_lag")
        for t in range(5):
            out=f(c,{1:Counter({("proc","a"):t})}, {1} if t>=2 else set())
            self.assertEqual(out[1][("proc","a")],t-2 if t>=2 else t)
        self.assertEqual(c.frozen,3)
    def test_counter_dropout(self):
        c=ReportCache();f=V.delayed_publish("report_counter_dropout")
        for t in range(4):
            q=f(c,{1:Counter({("proc","a"):t,("traffic","b"):t+1})}, {1} if t==2 else set())
            self.assertEqual(q[1][("traffic","b")],t+1)
            self.assertEqual(q[1][("proc","a")],0 if t==2 else t)
        self.assertEqual(c.frozen,1)
    def test_seeds_and_matrix(self):
        self.assertEqual(len(V.TEST)*2*24,3168)
        self.assertEqual(sum(len(s) for s in V.NOVEL.values())*24,576)
        self.assertEqual(len(set(V.NEW)),96)
        for seeds in (V.CAL,V.TEST,*V.NOVEL.values()):
            self.assertEqual(np.bincount([V.NEW.index(s)%6 for s in seeds]).tolist(),[len(seeds)//6]*6)
        f=Path(__file__).resolve().parents[1]/".github/workflows/v37-final-validation.yml"
        found=[(int(n),c) for n,c in re.findall(r"\{seed: (\d+), condition: (control|combined)\}",f.read_text())]
        expected=[(s,c) for s in V.CAL+V.TEST for c in V.V.CONDITIONS]+[(s,"combined") for ss in V.NOVEL.values() for s in ss]
        self.assertCountEqual(found,expected)
    def test_inference_roles(self):
        self.assertEqual(V.ARMS,("full","no_role_fixed","no_role_recal"))
