import unittest,ast,inspect
from collections import Counter
import numpy as np
import pandas as pd
from ss7lab import covariance_development as Q

class CovarianceTest(unittest.TestCase):
    def test_covariance(self):
        a=np.array([[1.,2.,np.nan],[2.,4.,1.],[3.,6.,2.]])
        c=Q.covariance(a)
        self.assertTrue(np.all(np.linalg.eigvalsh(c)>=Q.SHRINK-1e-10))
        np.testing.assert_allclose(c,c.T)
    def test_causality_and_mask(self):
        rng=np.random.default_rng(42);z=rng.normal(size=(360,4))
        w=np.array([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
        a=Q.whiten_projection(z,w);b=z.copy();b[220:]+=10.
        np.testing.assert_allclose(a[:220],Q.whiten_projection(b,w)[:220],equal_nan=True)
        self.assertTrue(np.isnan(a[:60]).all())
        b=z.copy();b[250,0]=np.nan
        out=Q.whiten_projection(b,w)
        self.assertTrue(np.isnan(out[250,0]))
        self.assertTrue(np.isfinite(out[250,1]))
    def test_frontier(self):
        d=pd.DataFrame(dict(nid=1,t=np.arange(100),role="SP",episode=-1,attack="normal",mode=""))
        d.loc[10:20,["episode","attack","mode"]]=[1,"compromise","truthful"]
        x=np.zeros(len(d));x[10:21]=1
        a=Q.optimistic_frontier(d,x,1,"fixture")
        self.assertEqual(len(a),6);self.assertTrue(all(q["hits"]==1 for q in a))
        x[10:21]=0
        self.assertTrue(all(q["hits"]==0 for q in Q.optimistic_frontier(d,x,1,"fixture")))
    def test_entrypoints(self):
        c=Counter(n.name for n in ast.parse(inspect.getsource(Q)).body if isinstance(n,ast.FunctionDef))
        self.assertTrue(all(v==1 for v in c.values()))
        self.assertEqual(len(set(Q.CAL+Q.TEST)),16)
if __name__=="__main__":unittest.main()
