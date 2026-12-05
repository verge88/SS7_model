import unittest
import numpy as np
from ss7lab import v28_ablation as A

class AblationTests(unittest.TestCase):
    def test_exact_shapley_additive(self):
        weights=np.arange(1,A.N+1)
        a=np.array([[sum(weights[j] for j in range(A.N) if m&(1<<j))] for m in range(1<<A.N)])
        np.testing.assert_allclose(A.shapley(a).ravel(),weights,atol=1e-9)
    def test_veto_and_rescue(self):
        x={k:np.zeros(3,bool) for k in A.FACTORS}
        x["v23_score"][:]=True;x["veto"][:]=True;x["rescue_config"][1]=True
        np.testing.assert_array_equal(A.node_decision(A.FULL,x),[False,True,False])
        np.testing.assert_array_equal(A.node_decision(A.FULL^(1<<A.FACTORS.index("veto")),x),[True,True,True])
    def test_retention_dependency(self):
        x={"edge_probe":np.array([True,False]),"edge_retention":np.array([True,True])}
        a=1<<A.FACTORS.index("edge_probe");b=1<<A.FACTORS.index("edge_retention")
        np.testing.assert_array_equal(A.edge_decision(b,x),[False,False])
        np.testing.assert_array_equal(A.edge_decision(a|b,x),[True,True])
