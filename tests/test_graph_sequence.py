import unittest
import importlib.util
import numpy as np
import pandas as pd
@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"torch optional outside benchmark")
class GraphTests(unittest.TestCase):
    def test_accumulation_resets(self):
        from ss7lab import graph_sequence as G
        y=G.accumulate([2.,2.,np.nan,2.,2.],[1,1,1,1,2],1.,1.,5.)
        np.testing.assert_array_equal(y,[1.,2.,0.,1.,1.])
    def test_seed_protocol(self):
        from ss7lab import graph_sequence as G
        self.assertEqual(len(G.NAMES),5)
        for run in G.E.RUNS:
            tr={G.seed_for(run,p) for p in G.R.TRAIN+G.R.CAL}
            te={G.seed_for(run,p) for p in G.TEST}
            self.assertEqual(len(tr),16)
            self.assertEqual(te,{81000+run})
            self.assertFalse(tr&te)
    def test_graph_causality(self):
        from ss7lab import graph_sequence as G
        topo=G.Topology(81001);ns=sorted(topo.monitored);n=64
        d=pd.DataFrame(dict(nid=np.repeat(ns,n),t=np.tile(np.arange(n),len(ns)),
            role=np.repeat([topo.nodes[i].role for i in ns],n),kie_received=1,kie_age=0))
        rng=np.random.default_rng(42)
        for k in G.SIGNALS:d[k]=rng.random(len(d))
        x=G.graph_features(d,topo)
        q=d.copy();q.loc[q.t>=50,G.SIGNALS[0]]=100.
        y=G.graph_features(q,topo)
        pd.testing.assert_frame_equal(x.loc[d.t<50],y.loc[d.t<50])
        self.assertEqual(len(x.columns),4*len(G.SIGNALS))
        q.loc[40,"kie_received"]=0
        self.assertTrue(G.graph_features(q,topo).iloc[40].isna().all())
if __name__=="__main__":unittest.main()
