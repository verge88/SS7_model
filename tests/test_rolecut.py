import unittest,ast,inspect
from collections import Counter
import numpy as np
import pandas as pd
from ss7lab import rolecut_development as Q
from ss7lab import detectors as D

class RoleCutTest(unittest.TestCase):
    def test_equivalence(self):
        d=pd.DataFrame(dict(nid=np.repeat([1,2],100),t=np.tile(np.arange(100),2),
          role=np.repeat(["SP","STP"],100),episode=-1,attack="normal",mode="",severity=0.,seed=1))
        d.loc[10:25,["episode","attack"]]=[1,"irsf"]
        d.loc[130:140,["episode","attack","mode"]]=[2,"compromise","truthful"]
        rng=np.random.default_rng(42);p={h:rng.random(len(d)) for h in ("irsf","compromise_behavior")}
        split=tuple(p)
        c=Q.expand_cuts({h:.5 for h in p},split)
        c["irsf@STP"]=.8;c["compromise_behavior@SP"]=.2
        Q.exact_equivalence(d,p,c,split)
        x,z=Q.collapse(d,p,c,split)
        np.testing.assert_allclose(x["irsf"][:100],p["irsf"][:100]-.5)
        np.testing.assert_allclose(x["irsf"][100:],p["irsf"][100:]-.8)
        self.assertEqual(z,{"irsf":0.,"compromise_behavior":0.})
    def test_shared_threshold(self):
        d=pd.DataFrame(dict(nid=np.repeat([1,2],100),t=np.tile(np.arange(100),2),
          role=np.repeat(["SP","STP"],100),episode=-1))
        p={"irsf":np.random.default_rng(8).random(len(d))}
        c={"irsf":.5}
        x,z=Q.collapse(d,p,Q.expand_cuts(c,("irsf",)),("irsf",))
        self.assertEqual(D.alarms(d,D.margins_for(p,c)),D.alarms(d,x))
        self.assertEqual(len(set(Q.CAL+Q.TEST)),24)
    def test_entrypoints(self):
        c=Counter(n.name for n in ast.parse(inspect.getsource(Q)).body if isinstance(n,ast.FunctionDef))
        self.assertTrue(all(v==1 for v in c.values()))
if __name__=="__main__":unittest.main()
