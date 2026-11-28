import unittest
import numpy as np
import pandas as pd
from ss7lab.forecast_development import matrices,residual_score,TRAIN,CAL,TEST
from ss7lab.network import OPS

class ForecastTest(unittest.TestCase):
    def frame(self):
        n=200;d=pd.DataFrame(dict(nid=np.repeat([1,2,3],n),t=np.tile(np.arange(n),3),kie_received=1,kie_age=0))
        for direction in ("in","out"):
            for op in OPS:d["reported_"+direction+"_"+op]=np.log1p(2+d.t%5)
        return d
    def test_causality_and_target_exclusion(self):
        d=self.frame();adj={"1":[2],"2":[1,3],"3":[2]}
        o,g,y,v=matrices(d,adj);q=d.copy();q.loc[(q.nid==1)&(q.t==150),"reported_in_sms"]=10
        a,b,c,w=matrices(q,adj)
        pd.testing.assert_frame_equal(o.loc[d.t<=150],a.loc[d.t<=150])
        pd.testing.assert_frame_equal(g.loc[(d.t<=150)&(d.nid==1)],b.loc[(d.t<=150)&(d.nid==1)])
        self.assertNotEqual(float(y.loc[150,"in_sms_volume"]),float(c.loc[150,"in_sms_volume"]))
        self.assertNotEqual(float(g.loc[350,"in_sms_volume_neighbor"]),float(b.loc[350,"in_sms_volume_neighbor"]))
        pd.testing.assert_frame_equal(y.loc[d.t<150],c.loc[d.t<150])
        self.assertTrue(v[150])
    def test_residual(self):
        np.testing.assert_allclose(residual_score(np.array([[3.,4.],[0,0]]),np.zeros(2),np.eye(2)),[5.,0.])
        self.assertEqual(len(set(TRAIN+CAL+TEST)),24)
if __name__=="__main__":unittest.main()
