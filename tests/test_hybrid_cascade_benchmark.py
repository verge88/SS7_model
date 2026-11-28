import unittest
import numpy as np
from ss7lab import hybrid_cascade_benchmark as C

class HybridTests(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(len(set(C.TRAIN+C.CAL+C.TEST)),24)
        self.assertEqual(len(C.ARMS),8)
    def test_feature_ablation(self):
        cols=["reported_proc_messages","processor_reported_proc_busy_ms_5_mean","role_SP","peer_sms","reported_log_in"]
        self.assertEqual(C.no_proc(cols),["role_SP","peer_sms","reported_log_in"])
        self.assertEqual(C.specialist(cols),["reported_proc_messages","role_SP","reported_log_in"])
    def test_anchor_disables_extra_head(self):
        ps=[{"irsf":np.array([.1,.2]),"compromise_behavior@SP":np.array([.5,.9]),
             "compromise_behavior@SCP":np.array([.5,.8]),"compromise_behavior@STP":np.array([.5,.7]),
             "compromise_behavior@IGW":np.array([.5,.6])}]
        c=C.anchors_for("hybrid_matched",ps,{"irsf":.15})[0]
        self.assertEqual(c["irsf"],.15)
        self.assertEqual(c["compromise_behavior@SP"],.9)
    def test_class_weights(self):
        y=np.array([0,0,1]);w=C.balance(y,np.array([1.,2.,3.]))
        self.assertAlmostEqual(w[y==0].sum(),w[y==1].sum())
if __name__=="__main__":unittest.main()
