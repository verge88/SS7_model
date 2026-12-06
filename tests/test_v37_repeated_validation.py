import unittest,re
from pathlib import Path
import numpy as np
from ss7lab import v37_repeated_validation as R
class RepeatedValidationTests(unittest.TestCase):
    def test_seed_registries(self):
        seen=set(R.BASE_NEW)
        for rep in R.REPETITIONS:
            cal,test,novel,new=R.registry(rep)
            self.assertFalse(seen.intersection(new))
            self.assertEqual(len(new),96)
            self.assertEqual((len(cal)*2+len(test)*2+sum(map(len,novel.values())))*24,4032)
            for s in (cal,test,*novel.values()):
                self.assertEqual(np.bincount([new.index(k)%6 for k in s]).tolist(),[len(s)//6]*6)
            seen.update(new)
        self.assertEqual(len(seen),1056)
    def test_sweep_strict_thresholds(self):
        truth=np.array([True,False,True,False,True])
        gate=np.array([True,True,False,False,True])
        score=np.array([.5,.5,.9,.9,.7])
        z=R.sweep(truth,gate,score,np.array([-1.,.5,.7,1.]))
        self.assertEqual(z["tp"],[2,1,0,0])
        self.assertEqual(z["fp"],[1,0,0,0])
        self.assertEqual(z["positive"],3)
        self.assertEqual(z["normal"],2)
    def test_reusable_matrix(self):
        d=Path(__file__).resolve().parents[1]/".github/workflows"
        w=(d/"v37-repeat-one.yml").read_text()
        found=[(int(n),c) for n,c in re.findall(r"\{seed: (\d+), condition: (control|combined)\}",w)]
        expected=[(s,c) for s in R.BASE_CAL+R.BASE_TEST for c in R.F.V.CONDITIONS]+[(s,"combined") for ss in R.BASE_NOVEL.values() for s in ss]
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),168)
        self.assertIn("artifact_id:",w)
        self.assertNotIn("name: v37-final-role-cut",w)
        self.assertIn("gh api --paginate",w)
