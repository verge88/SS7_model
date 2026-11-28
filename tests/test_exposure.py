import unittest,ast,inspect
from collections import Counter
import numpy as np
import pandas as pd
from ss7lab.network import Topology,Engine
from ss7lab import exposure_development as Q

class ExposureTest(unittest.TestCase):
    def test_audit_no_change(self):
        def run(on):
            t=Topology(7);e=Engine(t,8);e.exposure_enabled=on
            a=t.ends[0];b=next(x for x in t.ends if x!=a)
            e.transaction(a,b,"sms",3,audit=(0,a));e.run(30)
            return e,a,b
        e,a,b=run(True);f,_,_=run(False)
        self.assertEqual(e.stats,f.stats);self.assertEqual(e.bits,f.bits)
        self.assertEqual(e.exposure[0,a],6);self.assertEqual(e.exposure[0,b],6)
        self.assertFalse(f.exposure)
    def test_weighting(self):
        d=pd.DataFrame(dict(episode=[1,1,-1,-1,2]))
        y=np.array([True,True,False,False,False]);x=np.array([True,True,True,False,True])
        for arm,factor in (("base",1.),("downweight",.1),("hard",3.)):
            w=Q.weights(d,y,x,arm);self.assertAlmostEqual(w[y].sum(),1)
            self.assertAlmostEqual(w[~y].sum(),1);self.assertAlmostEqual(w[2]/w[3],factor)
            self.assertAlmostEqual(w[3],w[4])
    def test_entrypoints(self):
        c=Counter(n.name for n in ast.parse(inspect.getsource(Q)).body if isinstance(n,ast.FunctionDef))
        self.assertTrue(all(v==1 for v in c.values()))
        self.assertEqual(len(set(Q.TRAIN+Q.CAL+Q.TEST)),24)
if __name__=="__main__":unittest.main()
