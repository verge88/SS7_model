import unittest,re
from pathlib import Path
import numpy as np
import pandas as pd
from ss7lab import v25_role_calibration as V

class V25Tests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame(dict(seed=[1]*5+[2]*3,nid=[1,1,1,2,2,1,1,1],t=[0,1,3,0,1,0,1,2],
            role=["SP"]*5+["STP"]*3,policy_warning=[False,False,False,True,False,False,False,False]))
    def test_past_only(self):
        d=self.frame();s=np.array([.99,.98,.98,.1,.9,.98,.97,.99])
        prev=V.lag(d,s)
        self.assertTrue(np.isnan(prev[[0,2,3,5]]).all())
        z=V.role_score(d,s,s,.5,"corroborated")
        for i in range(1,len(d)):
            np.testing.assert_array_equal(z[:i],V.role_score(d.iloc[:i],s[:i],s[:i],.5,"corroborated"))
    def test_roles_and_policy(self):
        d=self.frame();s=np.full(len(d),.9)
        p={"SP":dict(alpha=0.,mode="instant",cut=.95),"STP":dict(alpha=0.,mode="instant",cut=.85)}
        np.testing.assert_array_equal(V.role_alarm(d,s,s,p),[False,False,False,True,False,True,True,True])
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v25-role-calibration.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|test), seed: (\d+), condition: (control|combined)\}",f.read_text())]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
        self.assertEqual(len({(V.profile(s),V.lifetime(s),V.condition_for(s)) for s in V.CAL}),12)
