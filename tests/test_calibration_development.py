import unittest
import numpy as np
import pandas as pd
from ss7lab import calibration_development as Q

class CalibrationDevelopmentTest(unittest.TestCase):
    def test_peer_excess_leave_self_out(self):
        rows=[]
        for nid in range(4):
            for t in range(3):
                rows.append(dict(nid=nid,t=t,role="SP",episode=-1,attack="normal",
                                 mode="",severity=0.,seed=1))
        d=pd.DataFrame(rows)
        x=np.full(len(d),.10)
        target=d.index[(d.nid==0)&(d.t==1)][0]
        x[target]=.90
        z=Q.peer_excess(d,x)
        self.assertGreater(z[target],1.)
        peers=d.index[(d.t==1)&(d.nid!=0)]
        self.assertTrue(np.allclose(z[peers],0.))

    def test_peer_excess_missing_is_zero(self):
        d=pd.DataFrame(dict(nid=[0,1,2],t=[0,0,0],role=["STP"]*3,
                            episode=[-1]*3,attack=["normal"]*3,mode=[""]*3,
                            severity=[0.]*3,seed=[1]*3))
        z=Q.peer_excess(d,np.array([0.,.2,.3]))
        self.assertEqual(z[0],0.)

    def test_protocol_is_frozen(self):
        self.assertEqual(Q.CAL,tuple(range(54101,54109)))
        self.assertEqual(Q.TEST,tuple(range(54201,54209)))
        self.assertEqual(Q.RAW_CAL,12.)
        self.assertEqual(Q.NOTICE_CAL,1.5)
        self.assertEqual(Q.SPLIT,(Q.BEHAVIOR,))
        self.assertEqual(len(set(Q.CAL+Q.TEST)),16)

if __name__=="__main__":unittest.main()
