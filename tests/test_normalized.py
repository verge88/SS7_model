import unittest
import numpy as np
import pandas as pd
from ss7lab.network import OPS
from ss7lab.normalized_development import augment,cols,TRAIN,CAL,TEST

class NormalizedTest(unittest.TestCase):
    def frame(self):
        n=200;d=pd.DataFrame({"nid":np.repeat([1,2,3],n),"t":np.tile(np.arange(n),3),
            "role":"SP","kie_received":1,"kie_age":0,"attack":"normal","episode":-1,"mode":"","seed":1})
        for prefix in ("local_","reported_"):
            for direction in ("in","out"):
                for op in OPS:d[prefix+direction+"_"+op]=np.log1p(1.+d.t%7)
        return d
    def test_future_and_split(self):
        d=self.frame();a=augment(d,"reported_");q=d.copy()
        q.loc[q.t>150,"reported_in_sms"]=10.;q["attack"]="compromise"
        b=augment(q,"reported_");c=[x for x in a if x.startswith("norm_")]
        pd.testing.assert_frame_equal(a.loc[d.t<=150,c],b.loc[d.t<=150,c])
        self.assertTrue(np.isnan(a.loc[200,"norm_reported_in_sms_5_share"]))
        self.assertEqual(len(set(TRAIN+CAL+TEST)),16)
    def test_local_isolation(self):
        d=augment(self.frame(),"local_")
        c=cols(d,"local_extended")
        self.assertTrue(all(x.startswith(("local_","norm_local_","role_")) for x in c))
        self.assertFalse(any("peerdelta" in x for x in c))
if __name__=="__main__":unittest.main()
