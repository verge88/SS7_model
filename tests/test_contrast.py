import unittest
import numpy as np
import pandas as pd
from ss7lab.contrast_development import design,preprocess,smooth,columns,TRAIN,CAL,TEST

class ContrastTest(unittest.TestCase):
    def test_pair_symmetry(self):
        p=np.array([[2.,1.],[3.,1.]],np.float32);q=np.ones_like(p);n=np.zeros_like(p)
        x,y,w=design(p,q,n,np.array([.5,.5]),"contrast")
        np.testing.assert_array_equal(x[-4:-2],-x[-2:])
        self.assertTrue((x[-4:,-1]==0).all())
        self.assertTrue((y[-4:-2]==1).all());self.assertTrue((y[-2:]==0).all())
        self.assertAlmostEqual(w.sum(),len(w))
        a,b,c=design(p,q,n,np.array([.5,.5]),"point")
        np.testing.assert_array_equal(x[:len(a)],a)
    def test_features(self):
        d=pd.DataFrame(columns=["reported_in_sms","norm_reported_in_sms_5_logratio","graph_in_sms_5_own",
            "local_in_sms","tap_sms","audit","episode","reported_history_in_sms_js"])
        self.assertEqual(len(columns(d)),3)
        a=preprocess(np.array([[np.nan,20.]]),np.zeros(2),np.ones(2))
        np.testing.assert_allclose(a,[[0.,8.,0.,7.,0.,0.]])
    def test_missing_and_gap(self):
        d=pd.DataFrame(dict(nid=[1]*5+[2]*2,t=[0,1,2,4,5,0,1]))
        q=smooth(d,np.array([1.,3.,-1e6,5.,7.,9.,11.]))
        np.testing.assert_allclose(q,[1.,2.,-1e6,5.,6.,9.,10.])
        self.assertEqual(len(set(TRAIN+CAL+TEST)),24)
if __name__=="__main__":unittest.main()
