import unittest,re
from pathlib import Path
import numpy as np
import pandas as pd
from ss7lab import v27_fault_calibration as V

class V27Tests(unittest.TestCase):
    def test_edge_retention(self):
        e=pd.DataFrame(dict(seed=[1]*8,u=[1]*8,v=[2]*6+[3]*2,t=[0,1,2,3,4,6,0,1],
            confirmed=[True,False,False,False,True,False,False,False],
            state=[2,0,1,0,2,0,0,0]))
        np.testing.assert_array_equal(V.edge_hold(e,2),[True,True,False,False,True,False,False,False])
        for k in range(1,len(e)):
            np.testing.assert_array_equal(V.edge_hold(e,2)[:k],V.edge_hold(e.iloc[:k],2))
    def test_independent_channels(self):
        d=pd.DataFrame(dict(seed=[1]*4,nid=[1]*4,t=range(4),policy_warning=[True,False,False,False],report_warning=[False]*4))
        for h in V.V3.ATTACKS:d["baseline_"+h]=False
        s={h:np.zeros(4) for h in V.SPECIALISTS};s["service_config_fault"][1]=.9;s["link_failure"][2:]=[.9,.99]
        par=dict(cuts={h:(.8 if h=="service_config_fault" else .95) for h in V.CHANNELS},policy_windows=0,veto_cut=0.)
        np.testing.assert_array_equal(V.apply(d,np.zeros(4),dict(cut=.97,keep_report=False),s,par),[True,True,False,True])
    def test_matrix(self):
        f=Path(__file__).resolve().parents[1]/".github/workflows/v27-fault-calibration.yml"
        found=[(s,int(n),c) for s,n,c in re.findall(r"\{split: (cal|test), seed: (\d+), condition: (control|combined)\}",f.read_text())]
        expected=[("cal",s,c) for s,c in V.specs(V.CAL)]
        expected.extend(("test",s,c) for s in V.TEST for c in V.CONDITIONS)
        self.assertCountEqual(found,expected)
        self.assertEqual(len(found),len(set(found)))
