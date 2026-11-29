import unittest
import importlib.util
@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"torch optional outside benchmark")
class MiningTests(unittest.TestCase):
    def test_seed_protocol(self):
        from ss7lab import kie_specialist_mining as M
        seen=[]
        for r in M.RUNS:
            a=[M.seed_for(r,p) for p in M.TRAIN+M.CAL]
            b={M.seed_for(r,p) for p in M.TEST}
            self.assertEqual(len(b),1);self.assertEqual(len(set(a)|b),9)
            seen.extend(a+list(b))
        self.assertEqual(len(set(seen)),45)
        self.assertTrue(all(s>93005 for s in seen))
    def test_mining_and_targets(self):
        import numpy as np
        import pandas as pd
        from ss7lab import kie_specialist_mining as M
        d=pd.DataFrame(dict(role=np.repeat(M.ROLES,12),episode=-1,attack="normal",mode="",kie_received=1,kie_age=0))
        for i in range(0,len(d),12):
            d.loc[i,["episode","attack","mode"]]=[i,"compromise","truthful"]
            d.loc[i+1,["episode","attack","mode"]]=[i+1,"compromise","adaptive"]
            d.loc[i+2,"kie_received"]=0
        score=np.arange(len(d),dtype=float)
        a,b=M.selections(d,score,77,per_role=4)
        self.assertEqual(len(a),len(b))
        np.testing.assert_array_equal(a[d.episode.to_numpy()[a]>=0],b[d.episode.to_numpy()[b]>=0])
        self.assertTrue(np.all(d.kie_received.to_numpy()[a]==1))
        self.assertTrue(np.all(d.kie_received.to_numpy()[b]==1))
        for r in M.ROLES:
            u=a[(d.episode.to_numpy()[a]<0)&(d.role.to_numpy()[a]==r)]
            v=b[(d.episode.to_numpy()[b]<0)&(d.role.to_numpy()[b]==r)]
            self.assertEqual(len(u),4);self.assertEqual(len(v),4)
            self.assertGreaterEqual(score[v].sum(),score[u].sum())
        y=M.targets(d);self.assertTrue(np.array_equal(y[:,0],y[:,1]+y[:,2]))
    def test_weights(self):
        import numpy as np
        from ss7lab import kie_specialist_mining as M
        y=np.array([0,0,0,1,1,1]);ep=np.array([-1,-1,3,7,7,9])
        w=M.weights(y,ep)
        self.assertAlmostEqual(w[y==0].sum(),3.)
        self.assertAlmostEqual(w[y==1].sum(),3.)
        self.assertAlmostEqual(w[ep==7].sum(),w[ep==9].sum())
        self.assertAlmostEqual(w[ep<0].sum(),2.4)
if __name__=="__main__":unittest.main()
