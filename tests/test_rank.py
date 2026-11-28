import unittest,ast,inspect
from collections import Counter
import numpy as np
import pandas as pd
from ss7lab.network import Topology,Engine
from ss7lab import rank_development as Q

class RankTest(unittest.TestCase):
    def test_audit_target_does_not_change_transport(self):
        def run(target):
            t=Topology(7);e=Engine(t,8);e.episode_exposure_enabled=True
            a=t.ends[0];b=next(x for x in t.ends if x!=a)
            e.transaction(a,b,"sms",3,audit=(1,target));e.run(30)
            return e,a,b
        e,a,b=run(0);f,_,_=run(1)
        self.assertEqual(e.stats,f.stats);self.assertEqual(e.bits,f.bits)
        self.assertEqual(e.episode_exposure,f.episode_exposure)
        self.assertEqual(e.episode_exposure[0][1,a],6)
    def test_pair_rules(self):
        d=pd.DataFrame(dict(nid=[1,2,3,4],t=10,episode=[1,-1,-1,2],role=["STP","STP","SP","STP"],
            attack=["compromise","normal","normal","irsf"],mode=["truthful","","",""],kie_received=1,kie_age=0))
        a=pd.DataFrame(dict(episode=1,nid=[1,2,3,4],t=10,messages=[10,4,50,100]))
        p,c=Q.pair_rows(d,a)
        self.assertEqual(set(p.other_ix),{1,2})
        self.assertEqual(Q.choose_pairs(p).other_ix.iloc[0],1)
        self.assertEqual(c.same_role_windows.iloc[0],1)
        self.assertEqual(c.delivered_windows.iloc[0],1)
        d.loc[1,"kie_received"]=0
        p,c=Q.pair_rows(d,a)
        self.assertEqual(Q.choose_pairs(p).other_ix.iloc[0],2)
        self.assertEqual(c.same_role_windows.iloc[0],0)
    def test_entrypoints(self):
        c=Counter(n.name for n in ast.parse(inspect.getsource(Q)).body if isinstance(n,ast.FunctionDef))
        self.assertTrue(all(v==1 for v in c.values()))
        self.assertEqual(len(set(Q.TRAIN+Q.CAL+Q.TEST)),24)
if __name__=="__main__":unittest.main()
