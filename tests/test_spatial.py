import unittest,ast,inspect
from collections import Counter
import numpy as np
import pandas as pd
from ss7lab import spatial_development as Q

class SpatialTest(unittest.TestCase):
    def test_spatial_missing_and_alignment(self):
        d=pd.DataFrame(dict(nid=np.repeat([1,2,3],2),t=np.tile([0,1],3)))
        x=np.array([5.,5.,4.,np.nan,2.,2.])
        adj={"1":[2,3],"2":[1],"3":[1]}
        a=Q.spatial(d,x,adj)
        np.testing.assert_allclose(a,[3.5,4.,1.5,np.nan,-.5,-.5],equal_nan=True)
        self.assertEqual(Q.spatial(d,x,{"1":[],"2":[],"3":[]})[0],5.)
    def test_adaptive_causality(self):
        d=pd.DataFrame(dict(nid=np.repeat([1,2],400),t=np.tile(np.arange(400),2)))
        x=np.linspace(.1,.9,len(d));z=np.ones(len(d));fresh=np.ones(len(d),bool)
        a=Q.adaptive(d,x,z,fresh);y=x.copy();y[301:400]=.99
        b=Q.adaptive(d,y,z,fresh)
        np.testing.assert_allclose(a[:301],b[:301])
        np.testing.assert_allclose(a[400:],b[400:])
        self.assertEqual(a[0],1.);self.assertEqual(a[400],1.)
        self.assertEqual(Q.filled(np.array([np.nan]))[0],Q.MISSING)
    def test_entrypoints(self):
        c=Counter(n.name for n in ast.parse(inspect.getsource(Q)).body if isinstance(n,ast.FunctionDef))
        self.assertTrue(all(v==1 for v in c.values()))
        self.assertEqual(len(Q.CAL),16);self.assertEqual(len(set(Q.REF+Q.CAL+Q.TEST)),28)
if __name__=="__main__":unittest.main()
