import unittest,re
from pathlib import Path
import numpy as np
import pandas as pd
from ss7lab import v28_technical_correlation as V

class V28Tests(unittest.TestCase):
    def test_bounded_audit(self):
        d=pd.DataFrame(dict(seed=[1]*6+[2],nid=[1]*5+[2,1],t=[0,1,2,4,5,0,0],
            policy_warning=[True,False,False,False,False,False,False]))
        s={"service_config_fault":np.array([.1,.8,.4,.8,.8,.8,.8])}
        par=dict(cut=.99,history=3,weak=.5)
        expected=[True,True,False,False,False,False,False]
        np.testing.assert_array_equal(V.typed_channel(d,s,"service_config_fault",par),expected)
        for k in range(1,len(d)):
            np.testing.assert_array_equal(V.typed_channel(d.iloc[:k],{h:v[:k] for h,v in s.items()},"service_config_fault",par),expected[:k])
    def test_edge_entity_not_node(self):
        d=pd.DataFrame(dict(seed=[1]*2,nid=[3]*2,t=[1,2],fault=["memory_leak"]*2,fault_episode=[1]*2))
        e=pd.DataFrame(dict(seed=[1]*2,u=[1]*2,v=[2]*2,t=[1,2]))
        rows=V.correlate_for_evaluation(d,e,np.array([True,True]),np.array([False,True]),{})
        self.assertEqual(rows[0]["union_hits"],1)
        self.assertEqual(rows[0]["node_hits"],1)
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v28-technical-correlation.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|test), seed: (\d+), condition: (control|combined)\}",f.read_text())]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
