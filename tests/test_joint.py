import unittest
import numpy as np
import pandas as pd
from ss7lab.joint_development import World,quality,CAL,TEST
from ss7lab import detectors as D

class JointTest(unittest.TestCase):
    def test_sparse_equals_exact(self):
        n=100;d=pd.DataFrame(dict(nid=np.repeat([1,2],n),t=np.tile(np.arange(n),2),
            episode=-1,attack="normal",mode="",severity=0.,seed=1,role=np.repeat(["SP","STP"],n)))
        d.loc[10:25,["episode","attack","mode"]]=[1,"compromise","truthful"]
        d.loc[130:140,["episode","attack"]]=[2,"irsf"]
        rng=np.random.default_rng(42);p={h:rng.random(len(d)) for h in ("compromise","irsf")}
        p["compromise"][10:20]=2;p["irsf"][130:136]=2
        w=World(d,p,10000,10000)
        for v in (.2,.5,.9,1.5,2.0):
            cuts={h:v for h in p}
            a,b,c=w.evaluate([w.entry(h,v) for h in p],True)
            raw,false=D.budget_counts(d,p,cuts)
            m,e,_=D.measure(d,p,cuts,"test",1)
            self.assertEqual(b,len(raw));self.assertEqual(c,len(false))
            self.assertEqual(a.sum(),m["detected"])
            self.assertEqual(list(a.astype(int)),[x["detected"] for x in e])
    def test_class_floor(self):
        a=dict(worst=0.,recall=.85,macro=.8,truthful=.4,worst_raw=0.,worst_notice=0.,total_raw=0.)
        b=dict(a,worst=.5,recall=.8)
        self.assertGreater(quality(b),quality(a));self.assertEqual(len(set(CAL+TEST)),16)
if __name__=="__main__":unittest.main()
