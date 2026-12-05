import unittest,re
from pathlib import Path
import numpy as np
import pandas as pd
from ss7lab import v26_technical as V

class V26Tests(unittest.TestCase):
    def frame(self):
        d=pd.DataFrame(dict(seed=[1]*5+[2]*3,nid=[1,1,1,2,2,1,1,1],t=[0,1,2,0,1,0,1,2],
            attack=["normal"]*8,fault=["none"]*8,policy_warning=[True,False,False,False,False,False,False,False],report_warning=[False]*8))
        for h in V.V3.ATTACKS:d["baseline_"+h]=False
        return d
    def test_policy_history(self):
        d=self.frame()
        np.testing.assert_array_equal(V.policy_recent(d,2),[True,True,False,False,False,False,False,False])
        for i in range(1,len(d)):
            np.testing.assert_array_equal(V.policy_recent(d,3)[:i],V.policy_recent(d.iloc[:i],3))
    def test_protected(self):
        d=self.frame();d.loc[1,"baseline_"+V.V3.ATTACKS[0]]=True;d.loc[2,"report_warning"]=True
        old=np.full(len(d),.99);scores={h:np.zeros(len(d)) for h in V.SPECIALISTS}
        scores["link_failure"][6]=.99
        a=V.apply(d,old,dict(cut=.97,keep_report=False),scores,dict(rescue_cut=.95,veto_cut=.5,policy_windows=0))
        np.testing.assert_array_equal(a,[True,True,True,False,False,False,True,False])
        d["attack"]="compromise";d["fault"]="memory_leak"
        np.testing.assert_array_equal(a,V.apply(d,old,dict(cut=.97,keep_report=False),scores,dict(rescue_cut=.95,veto_cut=.5,policy_windows=0)))
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v26-technical.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (train|cal|test), seed: (\d+), condition: (control|combined)\}",f.read_text())]
        expected=[(V.split(s),s,c) for s,c in V.specs(V.TRAIN)+V.specs(V.CAL)]
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
