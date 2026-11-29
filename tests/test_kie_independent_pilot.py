import unittest
import importlib.util
import numpy as np
import pandas as pd
@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"torch optional outside benchmark")
class IndependentTests(unittest.TestCase):
    def test_seed_protocol(self):
        from ss7lab import kie_independent_pilot as K
        seeds=[]
        for r in K.RUNS:
            a={K.seed_for(r,p) for p in K.TRAIN+K.CAL}
            b={K.seed_for(r,p) for p in K.TEST}
            self.assertEqual(len(a),8)
            self.assertEqual(len(b),1)
            self.assertFalse(a&b)
            seeds.extend(list(a|b))
            for ps in (K.TRAIN,K.CAL):
                self.assertEqual(len({K.params(r,p)[0] for p in ps}),4)
        self.assertEqual(len(set(seeds)),45)
    def test_feature_groups(self):
        from ss7lab import kie_independent_pilot as K
        c=["role_SP","txn_x","extra_edge_peer_x","extra_sensor_x","extra_tap_x"]
        self.assertEqual(K.choose_columns(c,[2,3],"base"),[0,1])
        self.assertEqual(K.choose_columns(c,[2,3],"edge"),[0,1,2])
        self.assertEqual(K.choose_columns(c,[2,3],"independent"),list(range(5)))
    def test_causality(self):
        from ss7lab import kie_independent_pilot as K
        n=100
        d=pd.DataFrame(dict(nid=np.repeat([1,2],n),t=np.tile(np.arange(n),2),
            kie_received=1,kie_age=0,sensor_log_in=1.,tap_voice=.1,edge_peer_in_voice_volume=1.))
        x=K.extra_features(d,("sensor_","tap_","edge_peer_"))
        q=d.copy();q.loc[q.t>=80,"sensor_log_in"]=10.
        y=K.extra_features(q,("sensor_","tap_","edge_peer_"))
        pd.testing.assert_frame_equal(x.loc[d.t<80],y.loc[d.t<80])
        q.loc[70,"kie_received"]=0
        self.assertTrue(K.extra_features(q,("sensor_","tap_","edge_peer_")).iloc[70].isna().all())
if __name__=="__main__":unittest.main()
