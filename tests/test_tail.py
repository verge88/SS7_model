import unittest
import numpy as np
import pandas as pd
from ss7lab.tail_development import tail_map,transform,report_column,REF,CAL,TEST,by_role

class TailTest(unittest.TestCase):
    def test_tail_ties_and_extrapolation(self):
        x=np.r_[np.zeros(100),np.ones(100),np.repeat(2.,3)]
        m=tail_map(x);q=transform(np.array([0.,1.,2.,2.01,2.1]),m)
        self.assertTrue(np.all(np.diff(q)>0))
        self.assertAlmostEqual(q[2],-np.log10(4/204))
        self.assertAlmostEqual(transform(np.array([2.]),m)[0],q[2])
    def test_roles(self):
        m={"SP":tail_map(np.arange(1000)),"STP":tail_map(np.arange(1000)+1000),
           "SCP":tail_map(np.arange(1000)),"IGW":tail_map(np.arange(1000))}
        d=pd.DataFrame({"role":["SP","STP"]})
        q=by_role(d,np.array([999.,1999.]),m)
        self.assertAlmostEqual(q[0],q[1])
    def test_report_mapping(self):
        self.assertEqual(report_column("local_in_sms"),"reported_in_sms")
        self.assertEqual(report_column("norm_local_in_sms_5_share"),"norm_reported_in_sms_5_share")
        self.assertEqual(report_column("role_SP"),"role_SP")
        with self.assertRaises(ValueError):report_column("tap_sms")
        self.assertEqual(len(set(REF+CAL+TEST)),16)
if __name__=="__main__":unittest.main()
