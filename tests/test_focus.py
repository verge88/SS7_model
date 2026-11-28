import unittest,ast,inspect
from collections import Counter
import numpy as np
import pandas as pd
from ss7lab import focus_development as Q

class FocusTest(unittest.TestCase):
    def test_budget_dp(self):
        self.assertEqual(Q.allocate([[0,2,2],[0,1,3]],2),3)
        self.assertEqual(Q.allocate([[0,2,2,2],[0,1,3,3]],3),5)
        self.assertEqual(Q.hits_at([0,1,1],[1,2],1),1)
    def test_role_frontier(self):
        d=pd.DataFrame(dict(nid=np.repeat([1,2],2880),t=np.tile(np.arange(2880),2),
            role=np.repeat(["SP","STP"],2880),episode=-1,attack="normal",mode=""))
        d.loc[10:20,["episode","attack","mode"]]=[1,"compromise","truthful"]
        d.loc[2890:2900,["episode","attack","mode"]]=[2,"compromise","truthful"]
        x=np.zeros(len(d));x[:2880]=10;x[10:21]=11;x[2890:2901]=1
        f=Q.role_frontier(d,x,1,"fixture")
        self.assertEqual(f[0]["shared_hits"],1);self.assertEqual(f[0]["role_hits"],2)
    def test_entrypoints(self):
        c=Counter(n.name for n in ast.parse(inspect.getsource(Q)).body if isinstance(n,ast.FunctionDef))
        self.assertTrue(all(v==1 for v in c.values()))
        self.assertEqual(len(set(Q.TRAIN+Q.CAL+Q.TEST)),24)
if __name__=="__main__":unittest.main()
