import unittest
import numpy as np
import pandas as pd
from ss7lab import ml_baseline_benchmark as B

class BenchmarkTests(unittest.TestCase):
    def test_disjoint(self):
        self.assertEqual(len(set(B.TRAIN+B.CAL+B.TEST)),24)
        self.assertEqual(len(B.ALL),12)
    def test_causal_sequence(self):
        d=pd.DataFrame({"nid":[1,1,1,2,2,2],"t":[1,2,4,1,2,3]})
        ix=B.lag_indices(d,np.arange(len(d)))
        np.testing.assert_array_equal(ix,[[0,0,0,0],[0,0,0,1],[2,2,2,2],[3,3,3,3],[3,3,3,4],[3,3,4,5]])
    def test_no_peer_features(self):
        c=["role_SP","reported_proc_messages","peer_sms","zone_in","norm_reported_in_sms_peerdelta","kie_age"]
        self.assertEqual(B.columns_for(c,"hgb_report_only"),["role_SP","reported_proc_messages","kie_age"])
    def test_lstm_probability(self):
        w={"weight_ih_l0":np.zeros((128,3),np.float32),"weight_hh_l0":np.zeros((128,32),np.float32),
           "bias_ih_l0":np.zeros(128,np.float32),"bias_hh_l0":np.zeros(128,np.float32),
           "out_weight":np.zeros((6,32),np.float32),"out_bias":np.zeros(6,np.float32)}
        np.testing.assert_allclose(B.lstm_predict(np.zeros((2,4,3),np.float32),w),np.ones((2,6))/6,rtol=1e-6)

if __name__=="__main__":unittest.main()
