import unittest
import numpy as np
import pandas as pd
from ss7lab.network import Topology,Engine,OPS
from ss7lab.graph_development import graph_features,TRAIN,CAL,TEST

class GraphAuditTest(unittest.TestCase):
    def test_audit_separation(self):
        t=Topology(7);a,b=t.ends[:2];e=Engine(t,8)
        e.transaction(a,b,"sms",3,0,(42,a));e.run(15)
        self.assertEqual(e.audit[42]["started"],3)
        self.assertEqual(e.audit[42]["completed"],3)
        self.assertEqual(e.audit[42]["target_hop_messages"],6)
        self.assertFalse(any("audit" in str(k) or 42 in k for c in e.stats.values() for k in c))
    def test_causality(self):
        n=200;d=pd.DataFrame(dict(nid=np.repeat([1,2,3],n),t=np.tile(np.arange(n),3),role="SP",kie_received=1,kie_age=0))
        for direction in ("in","out"):
            for op in OPS:d["reported_"+direction+"_"+op]=np.log1p(2+d.t%5)
        adj={"1":[2],"2":[1,3],"3":[2]}
        a=graph_features(d,adj);q=d.copy();q.loc[q.t>150,"reported_in_sms"]=10
        b=graph_features(q,adj)
        pd.testing.assert_frame_equal(a.loc[d.t<=150],b.loc[d.t<=150])
        self.assertEqual(len(set(TRAIN+CAL+TEST)),24)
if __name__=="__main__":unittest.main()
